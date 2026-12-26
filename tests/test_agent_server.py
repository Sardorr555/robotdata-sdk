"""An AI works with local archives through ``robotdata mcp`` (a real process, stdio)."""

import asyncio
import json
import sys

import numpy as np
import pytest

from robotdata_sdk import Dataset, Recorder, SourceSchema
from tests.test_m2 import record

pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters  # noqa: E402


def session(root, job, *args, env=None, mode="auto"):
    async def main():
        p = StdioServerParameters(command=sys.executable, env=env,
                                  args=["-m", "robotdata_sdk", "mcp", str(root), *args])
        async with Client(p, mode=mode) as c:
            async def use(tool, **a):
                r = await c.call_tool(tool, a)
                text = r.content[0].text if r.content else ""
                if r.is_error:
                    raise RuntimeError(text)
                try:
                    return json.loads(text)
                except ValueError:
                    return text
            return await job(c, use)
    return asyncio.run(main())


@pytest.mark.parametrize("mode", ["auto", "legacy"])
def test_review_and_publish(tmp_path, mode):
    record(tmp_path / "runs", n=3, steps=10)
    schema = SourceSchema.from_dict({
        "schema_version": 1, "name": "x",
        "observation": {"state": {"dtype": "float32", "shape": [2]}},
        "action": {"dtype": "float32", "shape": [2]}})
    with Recorder.local(tmp_path / "other", source="b", schema=schema) as rec:
        ep = rec.start_episode("wipe", mode="train_rollout", policy_id="p")
        limit = rec.max_queue
        for i in range(60):
            rec.max_queue = 0 if 20 <= i < 25 else limit
            q = np.array([i / 60 + (3 if i == 40 else 0), 1], np.float32)
            rec.try_log({"observation": {"state": q}, "action_sent": q,
                         "intervention": 30 <= i < 35, "action_source":
                         "human" if 30 <= i < 35 else "policy"}, t_ns=i * 20_000_000)
        rec.end_episode("success")

    async def job(c, use):
        names = {t.name for t in (await c.list_tools()).tools}
        assert "send_to_server" not in names and len(names) == 14  # no server was named
        o = await use("overview")
        assert {a["archive"]: a["episodes"] for a in o["archives"]} == {"runs": 3, "other": 1}
        with pytest.raises(RuntimeError, match="say which archive"):
            await use("publish_version", reason="first")
        v = await use("view_episode", archive="other", episode_id=ep[:8])
        assert v["human_corrections_s"] == [[0.6, 0.7]]
        assert v["lost_steps"] == [{"after_s": 0.38, "steps": 5}]
        s = v["signals"]["observation.state"]["dimensions"]
        assert (s[0]["at_s"], s[1]["frozen"]) == (0.8, True) and s[0]["largest_jump"] > 2.9
        d = await use("decide_episode", archive="other", episode_id=ep, decision="reject",
                      reason="a spike of 3 rad at 0.8 s")
        assert d["now"] == "excluded"
        p = await use("publish_version", archive="runs", reason="first version")
        assert p["episodes"] == {"train": 3}
        assert "3" in str(await use("verify", archive="runs"))
        r = await use("rules", archive="runs", accept_failures=True)
        assert r["changed"] and r["rules"]["accept_failures"]
        gone = next(e["id"] for e in (await use("list_episodes", archive="runs"))["episodes"])
        w = await use("revoke_episode", archive="runs", episode_id=gone, reason="no consent")
        assert w["done"] is False and w["versions_that_close"] == [p["version"]]
        for path in ("..", "/etc", "runs/../../x"):
            with pytest.raises(RuntimeError, match="outside"):
                await use("scan_dataset", path=path)
    session(tmp_path, job, mode=mode)
    ds = Dataset.open(tmp_path / "other")
    assert ds.admissions()[ep].manual["author"] == "ai-agent"
    assert Dataset.open(tmp_path / "runs").admissions()  # nothing was revoked by a preview


def test_an_ai_sees_the_cameras(tmp_path):
    pytest.importorskip("av")
    from tests.test_video import record as film
    ep = film(tmp_path / "runs", cams=("top", "wrist"))

    async def job(c, use):
        r = await c.call_tool("view_episode", {"archive": "runs", "episode_id": ep, "frames": 3})
        assert [x.type for x in r.content] == ["text", "image"]
        facts = json.loads(r.content[0].text)
        assert facts["cameras"]["top"]["frames"] == 30
        r = await use("rules", archive="runs", required_cameras=["top", "left"])
        assert r["rules"]["required_cameras"] == ["left", "top"]
        assert (await use("view_episode", archive="runs", episode_id=ep, frames=0))["cameras"]
    session(tmp_path, job)


def test_export_and_import_back(tmp_path):
    record(tmp_path / "runs", n=2, steps=10)

    async def job(c, use):
        await use("export_lerobot", out="lero", fps=10)
        assert "lero" in str(await use("scan_dataset", path="lero"))
        await use("import_dataset", format="lerobot", path="lero", into="back",
                  action_source="human")
        o = await use("overview")
        assert next(a for a in o["archives"] if a["archive"] == "back")["episodes"] == 2
        with pytest.raises(RuntimeError, match="already exists"):
            await use("export_lerobot", out="lero", archive="runs", fps=10)
    session(tmp_path, job)


def test_server_only_if_the_person_named_it(tmp_path):
    record(tmp_path / "runs", n=1)

    async def job(c, use):
        tools = {t.name: t for t in (await c.list_tools()).tools}
        assert "https://team.example" in tools["send_to_server"].title
        assert "server" not in tools["send_to_server"].input_schema["properties"]
        with pytest.raises(RuntimeError, match="no key"):
            await use("send_to_server")
    session(tmp_path, job, "--server", "https://team.example", "--dataset", "d1")
