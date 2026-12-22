"""Sync client: send durable local parts to a Team server (spec §09, §16).

Only an explicit ``robotdata sync`` (or ``SyncClient``) sends anything; Community never needs a
server. The robot's control loop is never involved: the client reads finished part files from
the archive and the SQLite journal.

Protocol (API v1, see docs/protocol.md)::

    PUT /datasets/{d}/episodes/{e}            register by client UUID (repeat = same resource)
    PUT /episodes/{e}/streams/{s}/parts/{n}   bytes + X-Content-SHA256; same hash again = 200,
                                              another hash on the same number = 409
    PUT /episodes/{e}/manifest                202, or 409 listing missing parts
    GET /episodes/{e}                         parts the server has (used to reconcile)
    PUT /sources/{id}/heartbeat               every 5 s

Delivery: each part is confirmed by the server before it is marked synced; retries wait a random
1-60 s (exponential, honouring Retry-After). After a restart the client asks the server what it
has and sends only what is missing. A hash conflict stops that episode only and is reported;
other episodes keep flowing. Local data is never deleted to make room.
"""

from __future__ import annotations

import http.client
import json
import random
import shutil
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from robotdata_sdk._util import read_json, utc_now_iso
from robotdata_sdk._version import __version__
from robotdata_sdk.schema import SourceSchema
from robotdata_sdk.storage import Layout

API = "/api/v1"
MIN_DELAY, MAX_DELAY = 1.0, 60.0


class Transient(Exception):
    """Network down, timeout, 5xx, 429: try again later."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class SyncConflict(Exception):
    pass


@dataclass
class SyncReport:
    episodes_done: list[str] = field(default_factory=list)
    parts_sent: int = 0
    parts_already_there: int = 0
    conflicts: dict[str, str] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    transient: str | None = None
    retry_in_s: float | None = None


class Http:
    """Minimal JSON/bytes client on urllib (no extra dependencies in the core SDK)."""

    def __init__(self, server: str, key: str, timeout: float = 30.0, allow_insecure: bool = False):
        u = urllib.parse.urlparse(server)
        local = u.hostname in ("localhost", "127.0.0.1", "::1")
        if u.scheme != "https" and not (local or allow_insecure):
            raise ValueError("use https:// outside the local machine (spec §18)")
        self.base = server.rstrip("/") + API
        self.key = key
        self.timeout = timeout

    def request(self, method: str, path: str, *, body: bytes | None = None,
                json_body: Any = None, headers: dict[str, str] | None = None
                ) -> tuple[int, dict[str, Any]]:
        h = {"Authorization": f"Bearer {self.key}", "User-Agent": f"robotdata-sdk/{__version__}"}
        if json_body is not None:
            body = json.dumps(json_body).encode()
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.status, _json(resp.read())
        except urllib.error.HTTPError as e:
            payload = _json(e.read())
            if e.code in (429, 502, 503, 504) or e.code >= 500:
                ra = e.headers.get("Retry-After")
                raise Transient(f"HTTP {e.code} {payload.get('code', '')}",
                                float(ra) if ra and ra.isdigit() else None) from None
            return e.code, payload
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            raise Transient(f"network: {e}") from None

    def fetch(self, path: str, sink: Callable[[bytes], Any] | None = None) -> tuple[int, bytes]:
        """GET raw bytes: returned, or passed to ``sink`` block by block. Error bodies are
        returned."""
        req = urllib.request.Request(self.base + path, headers={
            "Authorization": f"Bearer {self.key}", "User-Agent": f"robotdata-sdk/{__version__}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                if sink is None:
                    return resp.status, resp.read()
                want = resp.headers.get("Content-Length")
                got = 0
                while block := resp.read(1 << 18):
                    sink(block)
                    got += len(block)
                if want is not None and got != int(want):
                    raise Transient("network: the answer was cut off")
                return resp.status, b""
        except urllib.error.HTTPError as e:
            body = e.read()
            if e.code == 429 or e.code >= 500:
                ra = e.headers.get("Retry-After")
                raise Transient(f"HTTP {e.code}",
                                float(ra) if ra and ra.isdigit() else None) from None
            return e.code, body
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            raise Transient(f"network: {e}") from None


def _json(raw: bytes) -> dict[str, Any]:
    try:
        return json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        return {}


class SyncClient:
    def __init__(self, root: str | Path, server: str, key: str, dataset_id: str, *,
                 source: str | None = None, timeout: float = 30.0, allow_insecure: bool = False,
                 rng: random.Random | None = None, sleep: Callable[[float], None] = time.sleep,
                 http: Http | None = None):
        self.layout = Layout(root)
        if not self.layout.is_archive():
            raise FileNotFoundError(f"{root} is not a robotdata archive")
        self.dataset_id = dataset_id
        self.source = source
        self.http = http or Http(server, key, timeout, allow_insecure)
        self.rng = rng or random.Random()
        self.sleep = sleep
        self.failures = 0
        self._db = sqlite3.connect(self.layout.journal, check_same_thread=False,
                                   isolation_level=None, timeout=30)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS sync_episodes (
                episode_id TEXT PRIMARY KEY, dataset_id TEXT NOT NULL,
                registered INTEGER NOT NULL DEFAULT 0, state TEXT NOT NULL DEFAULT 'pending',
                reconciled INTEGER NOT NULL DEFAULT 0, error TEXT, updated_at TEXT)""")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS sync_parts (
                episode_id TEXT NOT NULL, stream_id TEXT NOT NULL, part_no INTEGER NOT NULL,
                sha256 TEXT NOT NULL, synced_at TEXT,
                PRIMARY KEY (episode_id, stream_id, part_no))""")
        # every process start re-checks with the server what it already has
        self._db.execute("UPDATE sync_episodes SET reconciled=0 WHERE state='pending'")
        self._source_server_id: str | None = None

    def close(self) -> None:
        self._db.close()

    # -- selection ---------------------------------------------------------------
    def _candidates(self) -> list[dict[str, Any]]:
        out = []
        for ep_id in self.layout.episode_ids():
            meta = read_json(self.layout.episode_file(ep_id))
            if meta.get("import"):
                continue  # archive imports go through server import jobs, not sync
            if self.source and meta.get("source_id") != self.source:
                continue
            out.append(meta)
        return out

    def _state(self, ep_id: str) -> tuple[int, str, int]:
        row = self._db.execute("SELECT registered, state, reconciled FROM sync_episodes "
                               "WHERE episode_id=?", (ep_id,)).fetchone()
        if row is None:
            self._db.execute("INSERT INTO sync_episodes (episode_id, dataset_id, updated_at) "
                             "VALUES (?,?,?)", (ep_id, self.dataset_id, utc_now_iso()))
            return 0, "pending", 0
        return row

    def _set(self, ep_id: str, **fields: Any) -> None:
        cols = ", ".join(f"{k}=?" for k in fields)
        self._db.execute(f"UPDATE sync_episodes SET {cols}, updated_at=? WHERE episode_id=?",
                         (*fields.values(), utc_now_iso(), ep_id))

    def _local_parts(self, ep_id: str) -> list[sqlite3.Row]:
        cur = self._db.execute("SELECT stream_id, part_no, path, sha256, bytes FROM parts "
                               "WHERE episode_id=? ORDER BY stream_id, part_no", (ep_id,))
        return cur.fetchall()

    def _synced(self, ep_id: str) -> set[tuple[str, int]]:
        cur = self._db.execute("SELECT stream_id, part_no FROM sync_parts WHERE episode_id=? "
                               "AND synced_at IS NOT NULL", (ep_id,))
        return {(s, n) for s, n in cur.fetchall()}

    def _mark(self, ep_id: str, stream: str, n: int, sha: str) -> None:
        self._db.execute("INSERT OR REPLACE INTO sync_parts VALUES (?,?,?,?,?)",
                         (ep_id, stream, n, sha, utc_now_iso()))

    # -- one pass ------------------------------------------------------------------
    def run_once(self) -> SyncReport:
        """One pass over the archive. Network trouble ends the pass early (see retry_in_s)."""
        rep = SyncReport()
        try:
            for meta in self._candidates():
                self._episode(meta, rep)
            self.failures = 0
        except Transient as e:
            self.failures += 1
            rep.transient = str(e)
            rep.retry_in_s = self.backoff(e.retry_after)
        cur = self._db.execute("SELECT episode_id, state, error FROM sync_episodes "
                               "WHERE dataset_id=?", (self.dataset_id,))
        for ep_id, state, err in cur.fetchall():
            if state == "conflict":
                rep.conflicts[ep_id] = (err or "HASH_CONFLICT").split(":", 1)[0]
            elif state == "pending":
                rep.pending.append(ep_id)
        return rep

    def backoff(self, retry_after: float | None = None) -> float:
        cap = min(MAX_DELAY, MIN_DELAY * 2 ** max(0, self.failures - 1))
        delay = self.rng.uniform(MIN_DELAY, max(MIN_DELAY, cap))
        if retry_after is not None:
            delay = max(delay, min(retry_after, MAX_DELAY))
        return delay

    def _episode(self, meta: dict[str, Any], rep: SyncReport) -> None:
        ep_id = meta["episode_id"]
        registered, state, reconciled = self._state(ep_id)
        if state in ("done", "conflict", "skipped"):
            return
        manifest_path = self.layout.manifest_file(ep_id)
        manifest = read_json(manifest_path) if manifest_path.exists() else None
        if manifest and manifest.get("streams"):
            self._set(ep_id, state="skipped", error="STREAMS_NOT_SYNCED")
            rep.skipped[ep_id] = "external media streams are not synced yet"
            return
        if not registered:
            schema = self._schema(meta)
            code, body = self.http.request(
                "PUT", f"/datasets/{self.dataset_id}/episodes/{ep_id}",
                json_body={"meta": meta, "schema": schema})
            if code not in (200, 201):
                return self._fail(ep_id, code, body, rep)
            self._set(ep_id, registered=1)
        if not reconciled:
            self._reconcile(ep_id)
        done = self._synced(ep_id)
        for stream, n, path, sha, _size in self._local_parts(ep_id):
            if (stream, n) in done:
                continue
            data = (self.layout.root / path).read_bytes()
            code, body = self.http.request(
                "PUT", f"/episodes/{ep_id}/streams/{stream}/parts/{n}", body=data,
                headers={"X-Content-SHA256": sha, "Content-Type": "application/octet-stream"})
            if code == 201:
                rep.parts_sent += 1
            elif code == 200:
                rep.parts_already_there += 1
            else:
                return self._fail(ep_id, code, body, rep)
            self._mark(ep_id, stream, n, sha)
        if manifest is None:
            return  # still recording (or cut off): parts flow, the manifest comes later
        code, body = self.http.request("PUT", f"/episodes/{ep_id}/manifest",
                                       json_body={"manifest": manifest, "episode": meta})
        if code == 202:
            self._set(ep_id, state="done", error=None)
            rep.episodes_done.append(ep_id)
        elif code == 409 and body.get("code") == "MISSING_PARTS":
            for m in body.get("details", {}).get("missing", []):
                self._db.execute("DELETE FROM sync_parts WHERE episode_id=? AND stream_id=? "
                                 "AND part_no=?", (ep_id, m["stream_id"], m["part_no"]))
        else:
            self._fail(ep_id, code, body, rep)

    def _reconcile(self, ep_id: str) -> None:
        code, body = self.http.request("GET", f"/episodes/{ep_id}")
        if code == 200:
            local = {(s, n): sha for s, n, _p, sha, _b in self._local_parts(ep_id)}
            for p in body.get("parts", []):
                k = (p["stream_id"], p["part_no"])
                if local.get(k) == p["sha256"]:
                    self._mark(ep_id, k[0], k[1], p["sha256"])
        self._set(ep_id, reconciled=1)

    def _fail(self, ep_id: str, code: int, body: dict[str, Any], rep: SyncReport) -> None:
        err = body.get("code") or f"HTTP_{code}"
        if code == 409 and err in ("HASH_CONFLICT", "EPISODE_CONFLICT", "EPISODE_COMPLETE"):
            # stop exactly this record and tell the operator; the rest keeps going
            self._set(ep_id, state="conflict", error=f"{err}: {body.get('message', '')}")
            rep.conflicts[ep_id] = err
        elif code == 422 and body.get("retryable"):
            raise Transient(err)
        elif code in (401, 403):
            raise SyncConflict(f"server refused the key: {err}")
        elif code == 410:
            self._set(ep_id, state="skipped", error=err)
            rep.skipped[ep_id] = err
        else:
            self._set(ep_id, state="conflict", error=f"{err}: {body.get('message', '')}")
            rep.conflicts[ep_id] = err

    def _schema(self, meta: dict[str, Any]) -> dict[str, Any]:
        path = self.layout.schema_file(meta["source_id"])
        for cand in (path, path.with_name(f"schema-{meta['schema_hash'][:12]}.json")):
            if cand.exists():
                s = SourceSchema.load(cand)
                if s.schema_hash == meta["schema_hash"]:
                    return s.to_dict()
        raise FileNotFoundError(f"schema {meta['schema_hash'][:12]} for {meta['episode_id']}")

    # -- status ----------------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        q = self._db.execute
        pending = q("SELECT COUNT(*) FROM parts p WHERE NOT EXISTS (SELECT 1 FROM sync_parts s "
                    "WHERE s.episode_id=p.episode_id AND s.stream_id=p.stream_id AND "
                    "s.part_no=p.part_no AND s.synced_at IS NOT NULL)").fetchone()[0]
        synced = q("SELECT COUNT(*) FROM sync_parts WHERE synced_at IS NOT NULL").fetchone()[0]
        conflicts = q("SELECT COUNT(*) FROM sync_episodes WHERE state='conflict'").fetchone()[0]
        oldest = q("SELECT MIN(created_at) FROM parts p WHERE NOT EXISTS (SELECT 1 FROM "
                   "sync_parts s WHERE s.episode_id=p.episode_id AND s.stream_id=p.stream_id "
                   "AND s.part_no=p.part_no)").fetchone()[0]
        out = {"synced": synced, "pending_parts": pending, "conflicts": conflicts,
               "oldest_pending": oldest, "sdk_version": __version__,
               "disk_free_bytes": shutil.disk_usage(self.layout.root).free,
               "dropped": q("SELECT COALESCE(SUM(n), 0) FROM (SELECT MAX(seq_to) - MIN(seq_from) "
                            "+ 1 - SUM(rows) AS n FROM parts WHERE stream_id='steps' "
                            "GROUP BY episode_id)").fetchone()[0]}
        last = q("SELECT episode_id, rows, t_from_ns, t_to_ns FROM parts WHERE stream_id='steps' "
                 "ORDER BY created_at DESC, part_no DESC LIMIT 1").fetchone()
        if last:
            ep, rows, t0, t1 = last
            if rows > 1 and t1 > t0:
                out["rate_hz"] = round((rows - 1) * 1e9 / (t1 - t0), 2)
            try:
                out["policy_id"] = read_json(self.layout.episode_file(ep)).get("policy_id")
            except (OSError, ValueError):
                pass  # the status must never stop the upload
        return out

    def heartbeat(self) -> None:
        if self._source_server_id is None:
            code, body = self.http.request("GET", "/me")
            if code != 200 or not body.get("source_id"):
                return
            self._source_server_id = body["source_id"]
        self.http.request("PUT", f"/sources/{self._source_server_id}/heartbeat",
                          json_body=self.status())

    # -- loop ------------------------------------------------------------------------
    def run(self, stop: threading.Event | None = None, interval: float = 2.0,
            on_report: Callable[[SyncReport], None] | None = None) -> None:
        """Sync until ``stop`` is set: heartbeat every 5 s, retries with random backoff."""
        stop = stop or threading.Event()
        last_hb = 0.0
        while not stop.is_set():
            if time.monotonic() - last_hb >= 5.0:
                try:
                    self.heartbeat()
                except Transient:
                    pass
                last_hb = time.monotonic()
            rep = self.run_once()
            if on_report:
                on_report(rep)
            wait = rep.retry_in_s if rep.transient else interval
            stop.wait(wait)
