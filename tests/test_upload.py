"""`robotdata upload` and joining a dataset's schema. The server side is tested in its own
repository; here a small stand-in keeps the files and loses answers."""

from urllib.parse import parse_qs, unquote, urlparse

import numpy as np
import pytest

from robotdata_sdk import Dataset, FieldSpec, SourceSchema
from robotdata_sdk.adapters.common import adopt_schema
from robotdata_sdk.adapters.lerobot import import_lerobot
from robotdata_sdk.schema import SchemaError
from robotdata_sdk.sync import Transient
from robotdata_sdk.upload import ServerRefused, Uploader, files_to_send
from tests.test_lerobot import FIXTURE
from tests.test_m2 import record


class FakeServer:
    def __init__(self):
        self.files, self.calls, self.jobs, self.lose = {}, [], {}, set()

    def request(self, method, path, *, body=None, json_body=None, headers=None):
        self.calls.append((method, path, json_body))
        u = urlparse(path)
        p = u.path.strip("/").split("/", 3)
        if len(self.calls) in self.lose:
            if len(self.calls) % 2:
                self._put(u, body)  # done, but the answer never arrives
            raise Transient("network")
        if method == "PUT":
            return self._put(u, body)
        if path.endswith("/uploads"):
            return 201, {"id": "u1", "dataset_id": "d1", "files": []}
        if p[0] == "uploads" and method == "GET":
            return 200, {"id": "u1", "dataset_id": "d1", "files": [
                {"path": k, "bytes": len(v)} for k, v in self.files.items()]}
        if method == "POST":
            self.jobs["j"] = iter(["queued", "running", "done"])
            return 202, {"id": "j"}
        s = next(self.jobs["j"])
        return 200, {"status": s, "result": {"ok": 1} if s == "done" else None, "error": None}

    def _put(self, u, body):
        if u.path.count("/files/") != 1:
            return 200, {}
        name = unquote(u.path.split("/files/", 1)[1])
        at = int(parse_qs(u.query)["offset"][0])
        have = b"" if at == 0 else self.files.get(name, b"")
        if at != len(have):
            return 409, {"code": "OFFSET_MISMATCH", "details": {"bytes": len(have)}}
        self.files[name] = have + body
        return 200, {"path": name, "bytes": len(self.files[name])}


def test_blocks_arrive_whole_when_answers_are_lost(tmp_path, monkeypatch):
    monkeypatch.setattr("robotdata_sdk.upload.BLOCK", 100)
    d = tmp_path / "data set"
    (d / "sub").mkdir(parents=True)
    (d / ".hidden").write_text("no")
    (d / "a.bin").write_bytes(bytes(range(256)) * 3)
    (d / "sub" / "ü b.bin").write_bytes(b"x" * 100)
    (d / "empty").write_bytes(b"")
    srv = FakeServer()
    srv.lose = {3, 5, 6, 8}
    up = Uploader("http://localhost", "k", "d1", http=srv, sleep=lambda s: None)
    assert up.send(d) == "u1"
    assert srv.files == {"a.bin": bytes(range(256)) * 3, "sub/ü b.bin": b"x" * 100, "empty": b""}
    n = len(srv.calls)
    up.send(d, resume="u1")
    assert len(srv.calls) == n + 1                           # everything is there already
    assert up.scan("u1") == {"ok": 1} and up.start("u1", {"fps": 5}) == {"ok": 1}
    assert srv.calls[-4][2] == {"upload_id": "u1", "fps": 5}
    srv.request = lambda *a, **k: (403, {"code": "FORBIDDEN", "message": "no"})
    with pytest.raises(ServerRefused, match="FORBIDDEN"):
        up.send(d)


def test_archive_goes_with_its_camera_files(tmp_path):
    record(tmp_path / "a", 1)
    import_lerobot(FIXTURE, tmp_path / "a")
    Dataset.open(tmp_path / "a").publish()
    names = files_to_send(tmp_path / "a")
    media = {n: p for n, p in names.items() if n.startswith("media/")}
    want = {s["sha256"] for e in Dataset.open(tmp_path / "a").episodes()
            for s in (e.manifest or {}).get("streams", [])}
    assert {n[6:70] for n in media} == want and all(n.endswith(".mp4") for n in media)
    assert not [n for n in names if "journal" in n or "snapshots" in n]
    assert "robotdata.json" in names and any(n.endswith("/schema.json") for n in names)


def test_import_joins_a_dataset_with_the_same_signals(tmp_path):
    import_lerobot(FIXTURE, tmp_path / "plain", source_id="x")
    ds = Dataset.open(tmp_path / "plain")
    e = ds.episodes()[0]
    own = ds.schema_for("x")
    d = own.to_dict()
    d["name"] = "arm-v1"
    d["action"] = {**d["action"], "unit": "rad"}
    want = SourceSchema.from_dict(d)
    rep = import_lerobot(FIXTURE, tmp_path / "joined", source_id="x", schema=want)
    j = Dataset.open(tmp_path / "joined")
    assert {x.meta["schema_hash"] for x in j.episodes()} == {want.schema_hash}
    assert e.episode_id not in rep.ready                     # other units: another revision
    assert np.array_equal(j.episodes()[0].read()["action_sent"].to_pylist(),
                          e.read()["action_sent"].to_pylist())
    # its own schema changes nothing: a repeated import finds its episodes
    again = import_lerobot(FIXTURE, tmp_path / "plain", source_id="x", schema=own)
    assert not again.ready and len(again.duplicate) == len(ds)


def test_differences_are_all_named():
    f = FieldSpec("float32", (6,))
    a = SourceSchema("a", {"state": f, "extra": f}, f)
    b = SourceSchema("b", {"state": FieldSpec("float32", (7,)), "force": f},
                     FieldSpec("int64", (6,)))
    with pytest.raises(SchemaError) as e:
        adopt_schema(a, b)
    for word in ("observation.force is missing", "observation.extra is not", "[7]", "int64"):
        assert word in str(e.value)
    assert adopt_schema(a, SourceSchema("c", {"state": FieldSpec("float64", (6,)), "extra": f},
                                        f)).name == "c"


def test_cli_says_what_to_do(tmp_path, monkeypatch, capsys):
    from robotdata_sdk.cli import main
    monkeypatch.delenv("ROBOTDATA_KEY", raising=False)
    a = ["upload", str(tmp_path / "none"), "--server", "http://localhost:1", "--dataset", "d"]
    assert main(a) != 0
    monkeypatch.setenv("ROBOTDATA_KEY", "k")
    assert main(a) == 1 and "no such folder" in capsys.readouterr().err
