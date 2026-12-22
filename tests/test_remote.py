"""The trainer side of the protocol against an in-process fake (docs/protocol.md), and the
journal rules it relies on. The private server runs the same scenarios against the real API."""

import json

import numpy as np
import pytest

from robotdata_sdk import Dataset, Recorder, RunError, SnapshotUnavailable, SourceSchema
from robotdata_sdk.remote import RemoteDataset, ServerError
from robotdata_sdk.sync import Http, Transient
from tests.test_m2 import record


class FakeTeam:
    """Serves a local archive's versions and keeps what the trainer reports."""

    timeout = 5

    def __init__(self, ds: Dataset):
        self.ds, self.down, self.closed = ds, False, set()
        self.epochs: dict[int, str] = {}
        self.items: list[dict] = []
        self.results: dict[int, dict] = {}
        self.resumes: list[dict] = []
        self.patch = lambda page: page

    def _info(self, sid):
        s = self.ds.snapshot(sid)
        return {"id": s.id, "dataset_id": "d1", "manifest_sha256": s.manifest_sha256,
                "status": "unavailable" if s.id in self.closed else "available",
                "unavailable_reason": "revoked", "snapshot_status": "available",
                "snapshot_id": s.id}

    def request(self, method, path, *, body=None, json_body=None, headers=None):
        if self.down:
            raise Transient("down")
        path, _, _ = path.partition("?")
        p = path.strip("/").split("/")
        if p[0] == "datasets" and p[-1] == "latest":
            return 200, self._info(None)
        if p[0] == "datasets" and p[-1] == "runs":
            return 201, {"id": "run-1"}
        if p[0] == "snapshots" and len(p) == 2:
            return 200, self._info(p[1])
        if p[0] == "snapshots" and p[2] == "episodes":
            items, schemas = [], {}
            for r in self.ds.snapshot(p[1]).rows:
                ep = self.ds.episode(r["episode_id"])
                lay = self.ds.layout
                items.append({"episode_id": ep.episode_id, "meta": ep.meta,
                              "manifest": lay.manifest_file(ep.episode_id).read_text(),
                              "manifest_sha256":
                                  lay.manifest_hash_file(ep.episode_id).read_text().strip()})
                k = (ep.meta["source_id"], ep.meta["schema_hash"])
                schemas["/".join(k)] = self.ds.schema_for(*k).to_dict()
            return 200, self.patch({"items": items, "schemas": schemas, "next_cursor": None})
        if p[0] == "runs" and p[2] == "epochs" and len(p) == 4:
            k = int(p[3])
            sid = self.epochs.setdefault(k, (json_body or {}).get("offline_snapshot_id")
                                         or self.ds.snapshot().id)
            if sid in self.closed:
                return 410, {"code": "SNAPSHOT_UNAVAILABLE", "details": {"snapshot_id": sid}}
            return 200, self._info(sid)
        if p[-1] == "result":
            self.results[int(p[3])] = json_body
            return 200, {}
        if p[-1] == "confirmations":
            self.items += json_body["items"]
            return 200, {}
        if p[-1] == "resume":
            self.resumes.append(json_body)
            return 201, {}
        return 404, {"code": "NOT_FOUND"}

    def fetch(self, path, sink=None):
        if self.down:
            raise Transient("down")
        p = path.strip("/").split("/")
        if p[0] == "snapshots":
            return 200, (self.ds.root / "snapshots" / f"{p[1]}.json").read_bytes()
        data = self.ds.layout.part_file(p[1], p[3], int(p[5])).read_bytes()
        sink(data)
        return 200, b""


@pytest.fixture
def team(tmp_path):
    record(tmp_path / "srv", n=4, steps=5)
    ds = Dataset.open(tmp_path / "srv")
    ds.publish()
    return FakeTeam(ds)


def connect(team, tmp_path, name="cache"):
    return RemoteDataset("http://localhost", "d1", "k", cache=tmp_path / name, http=team)


def test_same_samples_and_order_as_a_local_run(team, tmp_path):
    with connect(team, tmp_path).training_run("r", seed=4) as run, \
            team.ds.training_run("r", seed=4) as local:
        a, b = run.begin_epoch(0), local.begin_epoch(0)
        assert a.ids == b.ids
        for x, y in zip(a.batches(4), b.batches(4), strict=True):
            np.testing.assert_array_equal(x.action, y.action)
            np.testing.assert_array_equal(x.mask, y.mask)
            run.report(x.ids, {"metrics": {"loss": np.float32(0.5), "note": "text"}})
        run.end_epoch(0, metrics={"val": np.float64(1)})
    steps = [i for i in team.items if i["kind"] == "step"]
    reads = [i for i in team.items if i["kind"] == "read"]
    assert [s["number"] for s in steps] == [1, 2, 3, 4, 5]
    assert [r["number"] for r in reads] == [0, 1, 2, 3, 4]
    assert steps[0]["metrics"] == {"loss": 0.5} and team.results[0]["metrics"] == {"val": 1.0}
    json.dumps(team.items)  # plain types only


def test_offline_start_uses_only_a_complete_copy(team, tmp_path):
    ds = connect(team, tmp_path)
    run = ds.training_run("r")
    team.down = True
    with pytest.raises(RunError, match="no complete version"):
        run.begin_epoch(0)
    team.down = False
    run.begin_epoch(0)
    run.end_epoch(0)
    team.down = True
    with pytest.warns(UserWarning, match="goes on"):
        assert len(run.begin_epoch(1)) == 20
    team.down = False
    run.close()


def test_known_revocation_holds_offline(team, tmp_path):
    ds = connect(team, tmp_path)
    run = ds.training_run("r")
    sid = run.begin_epoch(0).snapshot_id
    team.closed.add(sid)
    for down in (False, True):
        team.down = down
        with pytest.raises(SnapshotUnavailable), pytest.warns() if down else _nothing():
            run.begin_epoch(1)
    team.down = False
    run.close()


def _nothing():
    from contextlib import nullcontext
    return nullcontext()


@pytest.mark.parametrize("change", ["episode", "source", "path", "manifest"])
def test_server_cannot_write_outside_the_cache(team, tmp_path, change):
    def patch(page):
        it = page["items"][0]
        if change == "episode":
            it["episode_id"] = it["meta"]["episode_id"] = "../../evil"
        elif change == "source":
            it["meta"] = {**it["meta"], "source_id": "../evil"}
        elif change == "manifest":
            it["manifest"] = it["manifest"].replace("steps", "stepz")
        else:
            from robotdata_sdk._util import sha256_bytes
            m = json.loads(it["manifest"])
            m["parts"][0]["path"] = "../../evil.parquet"
            it["manifest"] = json.dumps(m)
            it["manifest_sha256"] = sha256_bytes(it["manifest"].encode())
        return page
    team.patch = patch
    with pytest.raises(RunError):
        connect(team, tmp_path / "x").pull()
    assert not list(tmp_path.rglob("*evil*"))


def test_refused_report_never_stops_training(team, tmp_path):
    ds = connect(team, tmp_path)
    run = ds.training_run("r")
    view = run.begin_epoch(0)
    real = team.request
    team.request = lambda m, p, **kw: (403, {"code": "FORBIDDEN"}) \
        if p.endswith("confirmations") else real(m, p, **kw)
    for b in view.batches(5):
        run.report(b.ids)
    assert not run.flush(10) and "FORBIDDEN" in run.report_problem
    assert run.usage()["samples"] == 20
    with pytest.warns(UserWarning, match="safe on disk"):
        run.close(1)
    team.request = real
    assert ds.send_reports() == {"r": "sent"}


def test_key_is_required_and_https_outside(tmp_path, monkeypatch):
    monkeypatch.delenv("ROBOTDATA_KEY", raising=False)
    with pytest.raises(ValueError, match="no key"):
        Dataset.connect("https://team.example.com", "d1", cache=tmp_path)
    with pytest.raises(ValueError, match="https"):
        Dataset.connect("http://team.example.com", "d1", "k", cache=tmp_path)
    assert issubclass(ServerError, RuntimeError) and Http("http://127.0.0.1:1", "k")


# -- journal rules shared with local runs


def test_rollback_to_an_earlier_epoch_drops_later_epochs(tmp_path):
    record(tmp_path, n=4, steps=5)
    ds = Dataset.open(tmp_path)
    ds.publish()
    with ds.training_run("r") as run:
        it = run.begin_epoch(0).batches(10)
        run.report(next(it).ids)
        run.checkpoint()
        run.report(next(it).ids)
        run.end_epoch(0)
        run.report(next(run.begin_epoch(1).batches(10)).ids)
        assert run.usage()["uses"] == 30
        run.resume_from_checkpoint()
        assert run.usage()["uses"] == 10
    # the process stops before the epoch is opened again: the restore point is kept
    with ds.training_run("r", resume=True) as again:
        assert again.next_epoch == 0 and len(again.begin_epoch(0)) == 10


def test_crash_before_the_first_checkpoint_starts_over(tmp_path):
    record(tmp_path, n=2, steps=5)
    ds = Dataset.open(tmp_path)
    ds.publish()
    run = ds.training_run("r")
    assert not run.resumed
    run.report(next(run.begin_epoch(0).batches(5)).ids)
    again = ds.training_run("r", resume=True)
    assert again.resumed and again.resume_from_checkpoint() is None  # no weights were saved
    assert again.usage()["uses"] == 0 and len(again.begin_epoch(0)) == 10


def test_torn_last_line_is_dropped(tmp_path):
    record(tmp_path, n=2, steps=5)
    ds = Dataset.open(tmp_path)
    ds.publish()
    run = ds.training_run("r")
    run.report(next(run.begin_epoch(0).batches(5)).ids)
    with open(run.journal_path, "ab") as f:
        f.write(b'{"event": "used", "n"')
    again = ds.training_run("r", resume=True)
    assert again.usage()["samples"] == 5 and len(again.begin_epoch(0)) == 5


def test_older_schema_of_a_source_is_used_for_its_episodes(tmp_path):
    def rec(shape, n):
        sch = SourceSchema.from_dict({
            "schema_version": 1, "name": "s",
            "observation": {"state": {"dtype": "float32", "shape": [shape]}},
            "action": {"dtype": "float32", "shape": [shape]}})
        with Recorder.local(tmp_path, source="arm", schema=sch) as r:
            for _ in range(n):
                r.start_episode("t", mode="demonstration")
                for i in range(5):
                    v = np.zeros(shape, np.float32)
                    r.try_log({"observation": {"state": v}, "action_sent": v,
                               "action_source": "human"}, t_ns=i * 10**8)
                r.end_episode("success")
    rec(3, 2)
    ds = Dataset.open(tmp_path)
    old = ds.publish().snapshot.id
    rec(4, 1)  # the source moves on to another schema
    with ds.training_run("r", snapshot=old) as run:
        b = next(run.begin_epoch(0).batches(4))
        assert b.observation["state"].shape == (4, 3)
