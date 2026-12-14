"""Acceptance slices: C01 (offline + portable archive), C08 (overflow, crash recovery)."""

import shutil
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

from robotdata_sdk import Dataset, Recorder
from tests.conftest import ARM_SCHEMA, fake_arm_steps


def record(root, schema, n_episodes=3, steps=150, **kw):
    expected = []
    with Recorder.local(root, source="arm-01", schema=schema, **kw) as rec:
        for e in range(n_episodes):
            ep = rec.start_episode("pick", mode="train_rollout", policy_id="pick@42")
            rows = list(fake_arm_steps(steps, seed=e))
            for t, step in rows:
                assert rec.try_log(step, t_ns=t) == "accepted"
            rec.end_episode(outcome="success", end_reason="task_end")
            expected.append((ep, rows))
    return expected


def test_c01_offline_record_and_move_archive(tmp_path, arm_schema):
    src = tmp_path / "machine-a" / "runs"
    expected = record(src, arm_schema)
    dst = tmp_path / "machine-b" / "runs"
    shutil.copytree(src, dst)
    shutil.rmtree(src)  # the original machine is gone

    ds = Dataset.open(dst)
    assert len(ds) == 3
    checks = ds.verify()
    assert all(c.status == "ready" and not c.issues for c in checks), checks
    for ep_id, rows in expected:
        ep = ds.episode(ep_id)
        t = ep.read().to_pydict()
        assert t["seq"] == list(range(len(rows)))
        assert t["t_ns"] == [r[0] for r in rows]
        got_q = np.array(t["observation.state"], dtype=np.float32)
        want_q = np.stack([r[1]["observation"]["state"] for r in rows])
        np.testing.assert_array_equal(got_q, want_q)
        np.testing.assert_array_equal(np.array(t["action_sent"], dtype=np.float32),
                                      np.stack([r[1]["action_sent"] for r in rows]))
        assert ep.meta["outcome"] == "success"
        assert ep.meta["schema_hash"] == arm_schema.schema_hash


def test_long_episode_rotates_parts(tmp_path, arm_schema, monkeypatch):
    monkeypatch.setattr("robotdata_sdk.storage.PART_MAX_SECONDS", 0.05)
    with Recorder.local(tmp_path, source="arm-01", schema=arm_schema) as rec:
        ep = rec.start_episode("pick", mode="demonstration")
        for t, step in fake_arm_steps(400):
            rec.try_log(step, t_ns=t)
            if t % 50_000_000 == 0:
                time.sleep(0.03)
        rec.end_episode("success")
    m = Dataset.open(tmp_path).episode(ep).manifest
    assert len(m["parts"]) > 1
    assert sum(p["rows"] for p in m["parts"]) == 400
    seqs = [(p["seq_from"], p["seq_to"]) for p in m["parts"]]
    # contiguous, no gaps
    assert all(a[1] + 1 == b[0] for a, b in zip(seqs, seqs[1:], strict=False))


def test_c08_overflow_losses_match_counter(tmp_path, arm_schema):
    total = 20_000
    with Recorder.local(tmp_path, source="arm-01", schema=arm_schema, max_queue=16) as rec:
        ep = rec.start_episode("pick", mode="demonstration")
        steps = list(fake_arm_steps(50))
        results = [rec.try_log(steps[i % 50][1]) for i in range(total)]
        rec.end_episode("unknown")
        st_before_close = rec.status()
    dropped = results.count("dropped")
    assert dropped > 0, "queue never overflowed; test is not exercising the drop path"
    assert st_before_close.accepted + st_before_close.dropped == total
    t = Dataset.open(tmp_path).episode(ep).read(columns=["seq"]).to_pydict()["seq"]
    gaps = total - len(t)
    assert gaps == dropped == st_before_close.dropped
    assert t == sorted(t) and len(set(t)) == len(t)  # no duplicate logical steps
    chk = Dataset.open(tmp_path).check_episode(ep)
    assert chk.status == "ready" and chk.dropped == dropped


CRASH_SCRIPT = textwrap.dedent("""
    import os, sys
    sys.path.insert(0, {tests!r})
    from robotdata_sdk import Recorder, SourceSchema
    from conftest import ARM_SCHEMA, fake_arm_steps
    rec = Recorder.local({root!r}, source="arm-01", schema=SourceSchema.from_dict(ARM_SCHEMA))
    rec.start_episode("pick", mode="demonstration", episode_id="crash-ep")
    steps = list(fake_arm_steps(300))
    for t, s in steps[:200]:
        rec.try_log(s, t_ns=t)
    assert rec.flush() == 0          # 200 steps are durable now
    for t, s in steps[200:]:
        rec.try_log(s, t_ns=t)       # these are only accepted in memory
    os._exit(1)                      # power cut: no close, no manifest
""")


def test_c08_crash_keeps_durable_parts(tmp_path):
    root = tmp_path / "runs"
    script = CRASH_SCRIPT.format(tests=str(Path(__file__).parent), root=str(root))
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 1, proc.stderr

    ds = Dataset.open(root)
    assert ds.check_episode("crash-ep").status == "recording"
    with Recorder.local(root, source="arm-01") as rec:
        assert rec.recovered == ["crash-ep"]
    ep = Dataset.open(root).episode("crash-ep")
    assert ep.status == "incomplete" and ep.meta["reason_code"] == "MISSING_PART"
    seqs = ep.read(columns=["seq"]).to_pydict()["seq"]
    assert len(seqs) >= 200 and seqs == list(range(len(seqs)))
    assert Dataset.open(root).check_episode("crash-ep").status == "incomplete"


def test_restart_same_id_no_duplicate_and_new_start_interrupts(tmp_path, arm_schema):
    with Recorder.local(tmp_path, source="arm-01", schema=arm_schema) as rec:
        a = rec.start_episode("pick", mode="demonstration", episode_id="ep-a")
        assert rec.start_episode("pick", mode="demonstration", episode_id="ep-a") == "ep-a"
        for t, s in fake_arm_steps(10):
            rec.try_log(s, t_ns=t)
        rec.start_episode("pick", mode="demonstration", episode_id="ep-b")
        rec.end_episode("success")
    ds = Dataset.open(tmp_path)
    assert len(ds) == 2
    assert ds.episode(a).meta["end_reason"] == "interrupted"
    assert ds.episode("ep-b").meta["outcome"] == "success"


def test_rollout_requires_policy(tmp_path, arm_schema):
    with Recorder.local(tmp_path, source="arm-01", schema=arm_schema) as rec:
        with pytest.raises(ValueError, match="policy"):
            rec.start_episode("pick", mode="train_rollout")


def test_try_log_latency_p99(tmp_path, arm_schema):
    """Spec §20: try_log p99 <= 2 ms for a small ready packet."""
    steps = [s for _, s in fake_arm_steps(100)]
    lat = []
    with Recorder.local(tmp_path, source="arm-01", schema=arm_schema) as rec:
        rec.start_episode("pick", mode="demonstration")
        for i in range(3000):
            t0 = time.perf_counter_ns()
            rec.try_log(steps[i % 100])
            lat.append(time.perf_counter_ns() - t0)
        rec.end_episode()
    p99_ms = np.percentile(lat, 99) / 1e6
    print(f"try_log p99 = {p99_ms:.3f} ms")
    assert p99_ms <= 2.0


def test_tampered_part_is_quarantined(tmp_path, arm_schema):
    expected = record(tmp_path, arm_schema, n_episodes=1, steps=20)
    ep_id = expected[0][0]
    ds = Dataset.open(tmp_path)
    part = tmp_path / ds.episode(ep_id).manifest["parts"][0]["path"]
    data = bytearray(part.read_bytes())
    data[len(data) // 2] ^= 0xFF
    part.write_bytes(bytes(data))
    chk = Dataset.open(tmp_path).check_episode(ep_id)
    assert chk.status == "quarantined"
    assert [i.code for i in chk.issues] == ["HASH_MISMATCH"]


def test_schema_file_persisted(tmp_path):
    from robotdata_sdk import SourceSchema
    s = SourceSchema.from_dict(ARM_SCHEMA)
    with Recorder.local(tmp_path, source="arm-01", schema=s):
        pass
    assert Dataset.open(tmp_path).schema_for("arm-01").schema_hash == s.schema_hash


def test_writer_error_does_not_hang_and_is_reported(tmp_path, arm_schema, monkeypatch):
    def boom(self):
        raise OSError("disk unplugged")

    monkeypatch.setattr("robotdata_sdk.storage.PartWriter.write", boom)
    rec = Recorder.local(tmp_path, source="arm-01", schema=arm_schema)
    rec.start_episode("pick", mode="demonstration", episode_id="ep-x")
    for t, s in fake_arm_steps(5):
        rec.try_log(s, t_ns=t)
    rec.end_episode("success")
    t0 = time.monotonic()
    with pytest.warns(RuntimeWarning, match="disk unplugged"):
        rec.close(timeout=10)
    assert time.monotonic() - t0 < 5
    assert "OSError: disk unplugged" in rec.status().errors[0]
    # the episode never got a manifest: it is not presented as ready
    assert Dataset.open(tmp_path).check_episode("ep-x").status == "recording"
