"""Sync client against an in-process fake of the API v1 protocol (docs/protocol.md).

The open SDK is tested without the private server: this fake implements just the contract
(idempotent registration, parts keyed by number with hash checks, 409 with missing parts).
"""

import hashlib
import json
import random
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from robotdata_sdk import Recorder
from robotdata_sdk.cli import main
from robotdata_sdk.sync import Http, SyncClient
from tests.conftest import ARM_SCHEMA


class Fake:
    def __init__(self):
        self.episodes: dict[str, dict] = {}
        self.parts: dict[tuple[str, str, int], str] = {}
        self.manifests: dict[str, dict] = {}
        self.puts: list[str] = []
        self.fail_next: list[tuple[int, dict]] = []  # injected (status, headers)
        self.heartbeats = 0
        self.lock = threading.Lock()


def make_handler(fake: Fake):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # keep test output clean
            pass

        def _send(self, code, body=None, headers=None):
            data = json.dumps(body or {}).encode()
            self.send_response(code)
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _body(self):
            n = int(self.headers.get("Content-Length", 0))
            return self.rfile.read(n)

        def _route(self, method):
            with fake.lock:
                if fake.fail_next:
                    code, headers = fake.fail_next.pop(0)
                    self._body()
                    return self._send(code, {"code": "UNAVAILABLE"}, headers)
            parts = self.path.split("/")[3:]  # after /api/v1
            if self.headers.get("Authorization") != "Bearer good-key":
                return self._send(401, {"code": "UNAUTHORIZED"})
            if method == "GET" and parts == ["me"]:
                return self._send(200, {"kind": "key", "source_id": "src-1"})
            if method == "PUT" and parts[0] == "sources":
                self._body()
                fake.heartbeats += 1
                return self._send(200, {"ok": True})
            if method == "PUT" and parts[0] == "datasets":
                ep, body = parts[3], json.loads(self._body())
                prev = fake.episodes.get(ep)
                if prev is not None and prev["task"] != body["meta"]["task"]:
                    return self._send(409, {"code": "EPISODE_CONFLICT"})
                fake.episodes[ep] = body["meta"]
                return self._send(200 if prev else 201, {"id": ep})
            if method == "GET" and parts[0] == "episodes":
                ep = parts[1]
                return self._send(200, {"parts": [
                    {"stream_id": s, "part_no": n, "sha256": h}
                    for (e, s, n), h in fake.parts.items() if e == ep]})
            if method == "PUT" and parts[0] == "episodes" and parts[2] == "streams":
                ep, stream, n = parts[1], parts[3], int(parts[5])
                data = self._body()
                sha = hashlib.sha256(data).hexdigest()
                if sha != self.headers["X-Content-SHA256"]:
                    return self._send(422, {"code": "HASH_MISMATCH", "retryable": True})
                fake.puts.append(f"{ep}/{n}")
                k = (ep, stream, n)
                if k in fake.parts:
                    if fake.parts[k] != sha:
                        return self._send(409, {"code": "HASH_CONFLICT"})
                    return self._send(200, {"status": "exists"})
                fake.parts[k] = sha
                return self._send(201, {"status": "stored"})
            if method == "PUT" and parts[0] == "episodes" and parts[2] == "manifest":
                ep, body = parts[1], json.loads(self._body())
                missing = [{"stream_id": p["stream_id"], "part_no": p["part_no"]}
                           for p in body["manifest"]["parts"]
                           if (ep, p["stream_id"], p["part_no"]) not in fake.parts]
                if missing:
                    return self._send(409, {"code": "MISSING_PARTS",
                                            "details": {"missing": missing}})
                fake.manifests[ep] = body["manifest"]
                return self._send(202, {"status": "accepted"})
            return self._send(404, {"code": "NOT_FOUND"})

        def do_GET(self):
            self._route("GET")

        def do_PUT(self):
            self._route("PUT")

    return H


@pytest.fixture
def server():
    fake = Fake()
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(fake))
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    fake.url = f"http://127.0.0.1:{srv.server_address[1]}"
    yield fake
    srv.shutdown()


def record(root, n=2, steps=30, flush_at=15):
    from robotdata_sdk import SourceSchema
    ids = []
    with Recorder.local(root, source="arm-01", schema=SourceSchema.from_dict(ARM_SCHEMA)) as rec:
        for e in range(n):
            ids.append(rec.start_episode("pick", mode="demonstration"))
            for i in range(steps):
                q = np.full(6, e + i, np.float32)
                rec.try_log({"observation": {"state": q, "gripper": np.float32(0)},
                             "action_sent": q}, t_ns=i * 10_000_000)
                if i == flush_at:
                    rec.flush()
            rec.end_episode("success")
    return ids


def client(root, fake, key="good-key", **kw):
    return SyncClient(root, fake.url, key, "ds-1", **kw)


def test_delivers_everything_once(tmp_path, server):
    ids = record(tmp_path)
    c = client(tmp_path, server)
    rep = c.run_once()
    assert sorted(rep.episodes_done) == sorted(ids) and rep.parts_sent == 4
    assert set(server.manifests) == set(ids)
    rep2 = c.run_once()
    assert rep2.parts_sent == 0 and rep2.episodes_done == []
    c.close()


def test_restart_reconciles_with_server(tmp_path, server):
    ids = record(tmp_path, n=1)
    # the server already has part 0 (an earlier run sent it, then the sender crashed)
    part0 = (tmp_path / "episodes" / ids[0] / "parts" / "steps-000000.parquet").read_bytes()
    server.parts[(ids[0], "steps", 0)] = hashlib.sha256(part0).hexdigest()
    rep = client(tmp_path, server).run_once()
    assert rep.parts_sent == 1 and rep.parts_already_there == 0  # reconcile skipped part 0
    assert server.puts == [f"{ids[0]}/1"]


def test_conflict_stops_only_that_episode(tmp_path, server):
    ids = record(tmp_path, n=3)
    server.parts[(ids[1], "steps", 0)] = "f" * 64  # another hash on that number
    c = client(tmp_path, server)
    c._db.execute("INSERT INTO sync_episodes (episode_id, dataset_id, reconciled) "
                  "VALUES (?, 'ds-1', 1)", (ids[1],))  # skip reconcile to force the PUT
    rep = c.run_once()
    assert rep.conflicts == {ids[1]: "HASH_CONFLICT"}
    assert sorted(rep.episodes_done) == sorted([ids[0], ids[2]])
    assert c.status()["conflicts"] == 1


def test_outage_backs_off_randomly_and_keeps_data(tmp_path, server):
    ids = record(tmp_path, n=1)
    c = SyncClient(tmp_path, "http://127.0.0.1:9", "good-key", "ds-1", rng=random.Random(0))
    delays = [c.run_once().retry_in_s for _ in range(10)]
    assert all(1 <= d <= 60 for d in delays) and delays[-1] > delays[0]
    assert c.status()["pending_parts"] == 2  # nothing lost, nothing marked sent
    c.close()
    assert client(tmp_path, server).run_once().episodes_done == ids


def test_retry_after_is_honoured(tmp_path, server):
    record(tmp_path, n=1)
    server.fail_next = [(503, {"Retry-After": "30"})]
    rep = client(tmp_path, server, rng=random.Random(0)).run_once()
    assert rep.transient and rep.retry_in_s >= 30


def test_https_required_for_remote_hosts():
    with pytest.raises(ValueError, match="https"):
        Http("http://team.example.com", "k")
    Http("https://team.example.com", "k")
    Http("http://localhost:8000", "k")


def test_cli_once(tmp_path, server, monkeypatch, capsys):
    record(tmp_path, n=1)
    monkeypatch.setenv("ROBOTDATA_KEY", "good-key")
    assert main(["sync", str(tmp_path), "--server", server.url, "--dataset", "ds-1",
                 "--once"]) == 0
    assert "1 episodes complete" in capsys.readouterr().out
    assert server.heartbeats == 1
    monkeypatch.setenv("ROBOTDATA_KEY", "bad")
    record(tmp_path / "b", n=1)
    assert main(["sync", str(tmp_path / "b"), "--server", server.url, "--dataset", "ds-1",
                 "--once"]) == 2


def test_status_reports_rate_model_losses_and_disk(tmp_path, server):
    from robotdata_sdk import SourceSchema
    with Recorder.local(tmp_path, source="arm", schema=SourceSchema.from_dict(ARM_SCHEMA)) as rec:
        rec.start_episode("pick", mode="train_rollout", policy_id="pick@7")
        limit = rec.max_queue
        for i in range(40):
            rec.max_queue = 0 if 10 <= i < 13 else limit
            q = np.zeros(6, np.float32)
            rec.try_log({"observation": {"state": q, "gripper": np.float32(0)},
                         "action_sent": q}, t_ns=i * 20_000_000)
        rec.end_episode("success")
    st = client(tmp_path, server).status()
    assert (st["rate_hz"], st["dropped"], st["policy_id"]) == (46.15, 3, "pick@7")
    assert st["disk_free_bytes"] > 0
