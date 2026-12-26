"""Train on versions published by a Team server (spec §12, §14).

    ds = Dataset.connect("https://team.example.com", "<dataset id>", cache="./cache")
    with ds.training_run("experiment-7", mode="follow_latest", policy_id="pick-v4") as run:
        ...                                        # the same loop as with a local archive

The cache is an ordinary local archive holding the versions that were pulled, so reading never
waits for the network. The run's journal on disk stays the source of truth; a background thread
delivers it to the server. If the server cannot be reached, training goes on, nothing is lost,
and the rest is delivered later (by this run, by a resumed one, or by ``robotdata report``).
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import shutil
import threading
import time
import uuid
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from robotdata_sdk._util import (
    atomic_write_bytes,
    atomic_write_json,
    fsync_dir,
    read_json,
    sha256_bytes,
    sha256_file,
)
from robotdata_sdk.dataset import Dataset
from robotdata_sdk.schema import SourceSchema
from robotdata_sdk.snapshots import (
    REMOTE_MARKER,
    Snapshot,
    SnapshotUnavailable,
    _set_latest,
    _snap_dir,
    load,
    require_available,
)
from robotdata_sdk.storage import Layout
from robotdata_sdk.sync import Http, Transient
from robotdata_sdk.training import RunError, TrainingRun

NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}")
BATCH_ITEMS, BATCH_BYTES = 200, 1_000_000


class ServerError(RuntimeError):
    """The server answered with a refusal that repeating will not change."""

    def __init__(self, status: int, body: dict[str, Any]):
        self.status, self.code = status, body.get("code") or f"HTTP_{status}"
        self.details = body.get("details") or {}
        super().__init__(f"{self.code}: {body.get('message', '')}")


MEDIA = re.compile(r"media/[0-9a-f]{64}(\.[A-Za-z0-9]{1,8})?")  # camera files, by content
MEDIA_STREAM = "media"


def _key(key: str | None) -> str:
    key = key or os.environ.get("ROBOTDATA_KEY")
    if not key:
        raise ValueError("no key: pass key= or set ROBOTDATA_KEY")
    return key


def _retry(f: Callable[[], Any], tries: int) -> Any:
    """Short retries for a call somebody is waiting for."""
    for i in range(tries):
        try:
            return f()
        except Transient as e:
            if i == tries - 1:
                raise
            time.sleep(max(random.uniform(0.2, 0.5) * 2 ** i, min(e.retry_after or 0, 10)))


class RemoteDataset(Dataset):
    def __init__(self, server: str, dataset_id: str, key: str | None = None, *,
                 cache: str | Path | None = None, allow_insecure: bool = False,
                 timeout: float = 30.0, http: Http | None = None):
        self.server = server.rstrip("/")
        self.http = http or Http(self.server, _key(key), timeout, allow_insecure)
        if not NAME.fullmatch(dataset_id):
            raise ValueError(f"bad dataset id {dataset_id!r}")
        if cache is None:
            host = re.sub(r"[^A-Za-z0-9.-]", "_", urlparse(self.server).netloc)
            cache = Path.home() / ".cache" / "robotdata" / host / dataset_id
        layout = Layout(cache)
        marker = layout.root / REMOTE_MARKER
        if layout.is_archive() and not marker.exists():
            raise ValueError(f"{cache} is a local archive with its own recordings; "
                             "choose another folder for the cache")
        if marker.exists() and read_json(marker)["dataset_id"] != dataset_id:
            raise ValueError(f"{cache} already holds another server dataset")
        layout.init()
        atomic_write_json(marker, {"server": self.server, "dataset_id": dataset_id})
        super().__init__(cache)
        self.dataset_id = dataset_id

    @classmethod
    def open_cache(cls, path: str | Path, key: str | None = None, **kw: Any) -> RemoteDataset:
        """The server dataset a cache folder was made from."""
        m = Path(path) / REMOTE_MARKER
        if not m.exists():
            raise FileNotFoundError(f"{path} is not a cache of a server dataset")
        info = read_json(m)
        return cls(info["server"], info["dataset_id"], key, cache=path, **kw)

    # -- calls ---------------------------------------------------------------
    def call(self, method: str, path: str, body: Any = None, *, tries: int = 4,
             headers: dict[str, str] | None = None) -> dict[str, Any]:
        status, out = _retry(lambda: self.http.request(method, path, json_body=body,
                                                       headers=headers), tries)
        if status >= 400:
            raise ServerError(status, out)
        return out

    # -- versions known to be closed -------------------------------------------
    @property
    def _closed_file(self) -> Path:
        return _snap_dir(self) / "unavailable.json"

    def closed(self, snapshot_id: str) -> str | None:
        f = self._closed_file
        return read_json(f).get(snapshot_id) if f.exists() else None

    def _close(self, snapshot_id: str, reason: str) -> SnapshotUnavailable:
        """Remember a revocation, so that a later offline start does not read it either."""
        f = self._closed_file
        known = read_json(f) if f.exists() else {}
        if snapshot_id not in known:
            atomic_write_json(f, {**known, snapshot_id: reason})
        return SnapshotUnavailable(f"version {snapshot_id} was closed on the server: {reason}",
                                   [{"code": "REVOKED", "snapshot_id": snapshot_id,
                                     "episode_id": None}])

    def _versions_call(self, path: str, snapshot_id: str) -> dict[str, Any]:
        try:
            return self.call("GET", path)
        except ServerError as e:
            if e.status == 410:
                raise self._close(e.details.get("snapshot_id") or snapshot_id, str(e)) from None
            raise

    # -- pull --------------------------------------------------------------------
    def snapshot(self, snapshot_id: str | None = None) -> Snapshot:
        """Bring a version (default: the server's current one) into the cache."""
        return self.pull(snapshot_id)

    def pull(self, snapshot_id: str | None = None, *, current: bool = False,
             progress: Callable[[int, int], None] | None = None, workers: int = 8) -> Snapshot:
        info = self._versions_call(f"/snapshots/{quote(snapshot_id, safe='')}" if snapshot_id
                                   else f"/datasets/{self.dataset_id}/snapshots/latest",
                                   snapshot_id or "latest")
        sid = info["id"]
        if info["dataset_id"] != self.dataset_id or not NAME.fullmatch(sid):
            raise RunError(f"version {sid} belongs to another dataset")
        if info["status"] != "available":
            raise self._close(sid, info.get("unavailable_reason") or "unavailable")
        done = _snap_dir(self) / f"{sid}.json"
        if not (done.exists() and done.with_suffix(".sha256").exists()
                and sha256_file(done) == info["manifest_sha256"]):
            self._fetch(sid, info["manifest_sha256"], progress, workers)
        snap = load(self, sid)
        if snapshot_id is None or current:
            latest = _snap_dir(self) / "latest.json"
            if not latest.exists() or read_json(latest)["snapshot_id"] != sid:
                _set_latest(self, sid, "pull", info.get("author"), info.get("reason") or "")
        return snap

    def _fetch(self, sid: str, want: str, progress: Callable[[int, int], None] | None,
               workers: int) -> None:
        status, raw = _retry(lambda: self.http.fetch(f"/snapshots/{sid}/manifest"), 4)
        if status >= 400:
            err = ServerError(status, json.loads(raw or b"{}"))
            raise self._close(sid, str(err)) if status == 410 else err
        if sha256_bytes(raw) != want:
            raise RunError(f"manifest of {sid} was damaged on the way")
        manifest = json.loads(raw)
        parts = self._metadata(sid, manifest)
        todo = {f["path"]: (f, parts[f["path"]]) for r in manifest["rows"] for f in r["files"]
                if not self._have(f)}
        self._download(todo, progress, workers)
        # The manifest comes last: a version is in the cache only when all of it is.
        dest = _snap_dir(self) / f"{sid}.json"
        atomic_write_bytes(dest, raw)
        atomic_write_bytes(dest.with_suffix(".sha256"), (want + "\n").encode())

    def _metadata(self, sid: str, manifest: dict[str, Any]
                  ) -> dict[str, tuple[str, str, int | str]]:
        """Write episode files and schemas; return {part path: (episode, stream, number)}."""
        parts: dict[str, tuple[str, str, int | str]] = {}
        seen: set[str] = set()
        shared: dict[str, set[str]] = {}
        cursor: str | None = ""
        while cursor is not None:
            page = self._versions_call(
                f"/snapshots/{sid}/episodes?limit=200&cursor={quote(cursor, safe='')}", sid)
            for s in page["schemas"].values():
                SourceSchema.from_dict(s)  # refuse anything that is not a schema
            for it in page["items"]:
                ep, meta = it["episode_id"], it["meta"]
                source = meta["source_id"]
                if not (NAME.fullmatch(ep) and NAME.fullmatch(source)) or \
                        meta["episode_id"] != ep:
                    raise RunError(f"unsafe name in version {sid}: {ep!r}, {source!r}")
                if sha256_bytes(it["manifest"].encode()) != it["manifest_sha256"]:
                    raise RunError(f"manifest of episode {ep} was damaged on the way")
                m = json.loads(it["manifest"])
                for p in m["parts"]:
                    parts[p["path"]] = (ep, p["stream_id"], p["part_no"])
                for st in m.get("streams", []):  # one file may serve many episodes
                    if MEDIA.fullmatch(st["uri"]) is None or st["sha256"] not in st["uri"]:
                        raise RunError(f"version {sid} lists an unexpected file {st['uri']!r}")
                    parts[st["uri"]] = (ep, MEDIA_STREAM, st["sha256"])
                    shared.setdefault(ep, set()).add(st["uri"])
                self._save_schema(source, SourceSchema.from_dict(
                    page["schemas"][f"{source}/{meta['schema_hash']}"]))
                atomic_write_bytes(self.layout.manifest_file(ep), it["manifest"].encode())
                atomic_write_bytes(self.layout.manifest_hash_file(ep),
                                   (it["manifest_sha256"] + "\n").encode())
                atomic_write_json(self.layout.episode_file(ep), meta)
                seen.add(ep)
            cursor = page["next_cursor"]
        for r in manifest["rows"]:
            for f in r["files"]:
                if f["path"] in shared.get(r["episode_id"], ()):
                    continue
                ep, stream, n = parts.get(f["path"], (None, "", 0))
                if r["episode_id"] not in seen or ep != r["episode_id"] or \
                        not NAME.fullmatch(stream) or \
                        f["path"] != self.layout.rel(self.layout.part_file(ep, stream, n)):
                    raise RunError(f"version {sid} lists an unexpected file {f['path']!r}")
        return parts

    def _save_schema(self, source: str, schema: SourceSchema) -> None:
        if self.schema_for(source, schema.schema_hash) is not None:
            return
        p = self.layout.schema_file(source)
        if p.exists():  # versions of several schemas live side by side
            p = p.with_name(f"schema-{schema.schema_hash[:12]}.json")
        atomic_write_json(p, schema.to_dict())

    def _have(self, f: dict[str, Any]) -> bool:
        p = self.root / f["path"]
        return p.exists() and p.stat().st_size == f["bytes"] and sha256_file(p) == f["sha256"]

    def _download(self, todo: dict[str, tuple[dict[str, Any], tuple[str, str, int | str]]],
                  progress: Callable[[int, int], None] | None, workers: int) -> None:
        if not todo:
            return
        total, done = sum(f["bytes"] for f, _ in todo.values()), 0
        free = shutil.disk_usage(self.root).free
        if total > free:
            raise RunError(f"not enough disk space for this version: needs {total / 1e9:.1f} GB "
                           f"more, {free / 1e9:.1f} GB free")
        with ThreadPoolExecutor(max(1, workers)) as pool:
            jobs = [pool.submit(self._one, f, where) for f, where in todo.values()]
            try:
                for j, (f, _) in zip(jobs, todo.values(), strict=True):
                    j.result()
                    done += f["bytes"]
                    if progress:
                        progress(done, total)
            except BaseException:
                pool.shutdown(wait=True, cancel_futures=True)
                raise

    def _one(self, f: dict[str, Any], where: tuple[str, str, int | str]) -> None:
        ep, stream, n = where
        url = f"/episodes/{ep}/media/{n}" if stream == MEDIA_STREAM else \
            f"/episodes/{ep}/streams/{stream}/parts/{n}"
        dest = self.root / f["path"]
        dest.parent.mkdir(parents=True, exist_ok=True)

        def get() -> None:
            tmp = dest.with_name(f".{dest.name}.{uuid.uuid4().hex[:8]}.tmp")
            try:
                h = hashlib.sha256()
                with open(tmp, "wb") as out:
                    status, err = self.http.fetch(
                        url, sink=lambda block: (out.write(block), h.update(block)))
                    if status == 410:
                        raise SnapshotUnavailable(
                            f"episode {ep} was revoked during the download",
                            [{"code": "REVOKED", "episode_id": ep}])
                    if status >= 400:
                        raise ServerError(status, json.loads(err or b"{}"))
                    out.flush()
                    os.fsync(out.fileno())
                if h.hexdigest() != f["sha256"]:
                    raise Transient(f"{f['path']} was damaged on the way")
                os.replace(tmp, dest)
                fsync_dir(dest.parent)
            finally:
                tmp.unlink(missing_ok=True)

        _retry(get, 5)

    def _repair(self, snap: Snapshot) -> None:
        """Download again whatever is missing or damaged in the cache."""
        parts = self._metadata(snap.id, snap.manifest)
        self._download({f["path"]: (f, parts[f["path"]]) for r in snap.rows for f in r["files"]
                        if not self._have(f)}, None, 8)

    def check(self, snap: Snapshot) -> None:
        reason = self.closed(snap.id)
        if reason:
            raise self._close(snap.id, reason)
        try:
            require_available(self, snap)
        except SnapshotUnavailable as e:
            try:
                self._repair(snap)
            except (Transient, ServerError):
                raise e from None
            require_available(self, snap)

    def prune(self) -> int:
        """Delete cached episodes that no readable cached version needs; returns bytes freed."""
        keep: set[str] = set()
        for s in super().snapshots():
            if self.closed(s.id):
                s.path.unlink()
                s.path.with_suffix(".sha256").unlink(missing_ok=True)
            else:
                keep |= {r["episode_id"] for r in s.rows}
        freed = 0
        for ep in self.layout.episode_ids():
            if ep not in keep:
                d = self.layout.episode_dir(ep)
                freed += sum(p.stat().st_size for p in d.rglob("*") if p.is_file())
                shutil.rmtree(d)
        used = {st["uri"] for ep in keep if self.layout.manifest_file(ep).exists()
                for st in read_json(self.layout.manifest_file(ep)).get("streams", [])}
        for p in (self.root / "media").glob("*"):
            if f"media/{p.name}" not in used:
                freed += p.stat().st_size
                p.unlink()
        return freed

    # -- things that belong to the server -----------------------------------------
    def publish(self, **kw: Any) -> Any:
        raise RunError("versions of a server dataset are published on the server")

    def revert(self, snapshot_id: str, reason: str, **kw: Any) -> Any:
        raise RunError("versions of a server dataset are reverted on the server")

    # -- training ------------------------------------------------------------------
    def training_run(self, run_id: str, mode: str = "fixed", *, seed: int = 0,
                     snapshot: str | None = None, resume: bool | str = False,
                     policy_id: str | None = None, code_ref: str | None = None,
                     config: dict[str, Any] | None = None, split: str = "train",
                     cameras: Iterable[str] = (),
                     image_size: tuple[int, int] | None = None) -> RemoteRun:
        if not NAME.fullmatch(run_id):
            raise ValueError("a run name may hold latin letters, digits, dot, dash, underscore")
        if split != "train":
            raise ValueError("server runs train on the train split")
        exists = (self.root / "runs" / run_id / "run.json").exists()
        if resume == "auto":
            resume = exists
        info = None
        if not exists and not resume:
            r = self.call("POST", f"/datasets/{self.dataset_id}/runs", {
                "name": run_id, "mode": mode, "seed": seed, "snapshot_id": snapshot,
                "policy_id": policy_id, "code_ref": code_ref, "config": config or {}},
                headers={"Idempotency-Key": uuid.uuid4().hex})
            info = {"remote": {"server": self.server, "dataset_id": self.dataset_id,
                               "run_id": r["id"]}, "policy_id": policy_id}
        return RemoteRun(self, run_id, mode=mode, seed=seed, snapshot_id=snapshot,
                         resume=bool(resume), auto_publish=False, code_ref=code_ref,
                         config=config, cameras=cameras, image_size=image_size, _info=info)

    def send_reports(self, run_id: str | None = None, timeout: float = 600) -> dict[str, str]:
        """Deliver what earlier runs could not send. {run: "sent" or what went wrong}."""
        out = {}
        for f in sorted((self.root / "runs").glob("*/run.json")):
            name, info = f.parent.name, read_json(f)
            if "remote" not in info or (run_id and name != run_id):
                continue
            rep = Reporter(self, f.parent, info["remote"]["run_id"])
            rep.start()
            ok = rep.flush(timeout)
            rep.stop()
            out[name] = "sent" if ok else rep.problem or f"server unreachable ({rep.trouble})"
        return out


class RemoteRun(TrainingRun):
    """A training run on server versions. The loop is the same as for a local run."""

    ds: RemoteDataset

    def __init__(self, ds: RemoteDataset, run_id: str, **kw: Any):
        self._reporter: Reporter | None = None
        super().__init__(ds, run_id, **kw)
        if "remote" not in self.info:
            raise RunError(f"run {run_id} in this cache was not opened on the server")
        self.server_id: str = self.info["remote"]["run_id"]
        self._reporter = Reporter(ds, self.dir, self.server_id)
        self._reporter.start()

    @property
    def url(self) -> str:
        """The run's page in the web app."""
        return f"{self.ds.server}/r/{self.server_id}"

    def _event(self, event: str, **fields: Any) -> None:
        super()._event(event, **fields)
        if self._reporter:
            self._reporter.wake()

    # -- the version of an epoch -----------------------------------------------------
    def _check(self, snap: Snapshot) -> None:
        self.ds.check(snap)

    def _pause(self, epoch: int, e: SnapshotUnavailable, snap_id: str | None = None) -> None:
        self._event("read_paused", epoch=epoch, snapshot_id=snap_id, problems=e.problems)

    def _choose(self, epoch: int) -> Snapshot:
        mine = self._epoch_snapshots.get(epoch)
        body: dict[str, Any] = {}
        if mine:
            body["offline_snapshot_id"] = mine  # an epoch already begun keeps its version
        else:
            ev = self.events()
            begun = max((i for i, e in enumerate(ev) if e["event"] == "epoch_begin"), default=-1)
            acc = [e for e in ev[begun + 1:] if e["event"] == "snapshot_accepted"]
            if acc:
                body["accept_snapshot_id"] = acc[-1]["snapshot_id"]
        try:
            try:
                r = self.ds.call("PUT", f"/runs/{self.server_id}/epochs/{epoch}", body)
            except ServerError as e:
                if e.status == 410:
                    raise self.ds._close(e.details["snapshot_id"], str(e)) from None
                raise RunError(f"the server refused epoch {epoch}: {e}") from None
            if r["snapshot_status"] != "available":
                raise self.ds._close(r["snapshot_id"], "revoked")
            w = r.get("warning") or {}
            if w.get("code") == "INCOMPATIBLE_LATEST" and not mine:
                warnings.warn(f"latest version {w['candidate']} changes {w['changed']}; staying "
                              f"on {r['snapshot_id']} until run.accept_snapshot()", stacklevel=3)
                self._event("incompatible_latest", epoch=epoch, candidate=w["candidate"],
                            changed=w["changed"], staying_on=r["snapshot_id"])
            return self.ds.pull(r["snapshot_id"],
                                current=self.info["mode"] == "follow_latest" and not mine)
        except SnapshotUnavailable as e:
            self._pause(epoch, e)
            raise
        except Transient as e:
            return self._offline(epoch, e)

    def _offline(self, epoch: int, why: Transient) -> Snapshot:
        """Spec §14: without a network, go on with a complete pinned copy and say so."""
        sid = (self._epoch_snapshots.get(epoch) or self._last_epoch_snapshot()
               or self.info.get("pinned_snapshot_id"))
        try:
            snap = load(self.ds, sid) if sid else None
        except KeyError:
            snap = None
        if snap is None:
            raise RunError(f"server unreachable ({why}) and no complete version in the cache")
        warnings.warn(f"server unreachable ({why}); epoch {epoch} goes on with {snap.id}",
                      stacklevel=4)
        self._event("offline_epoch", epoch=epoch, snapshot_id=snap.id, error=str(why))
        return snap

    def accept_snapshot(self, snapshot_id: str, reason: str) -> None:
        if self.mode == "fixed":
            raise RunError("a fixed run keeps one snapshot; start a new run instead")
        self._event("snapshot_accepted", snapshot_id=self.ds.pull(snapshot_id).id, reason=reason)

    # -- delivery ----------------------------------------------------------------------
    @property
    def report_problem(self) -> str | None:
        """Why the server stopped accepting reports (None: it did not)."""
        return self._reporter.problem if self._reporter else None

    def flush(self, timeout: float = 30) -> bool:
        """Wait until the server has everything reported so far."""
        return self._reporter.flush(timeout)

    def close(self, timeout: float = 30) -> None:
        ok = self.flush(timeout)
        self._reporter.stop()
        if not ok:
            warnings.warn(f"part of the report of {self.run_id} is not on the server yet "
                          f"({self._reporter.problem or self._reporter.trouble}). It is safe on "
                          f"disk; send it later: robotdata report {self.ds.root}", stacklevel=2)

    def __exit__(self, exc_type, exc, tb) -> None:
        super().__exit__(exc_type, exc, tb)
        self.close(30 if exc_type is None else 5)


class Reporter:
    """Delivers a run's journal to the server, in order, at least once.

    Numbers of steps and reads come from the journal itself, so anything sent twice is the same
    call. The position is saved after the server's answer, never before."""

    def __init__(self, ds: RemoteDataset, folder: Path, server_id: str):
        self.ds, self.server_id = ds, server_id
        self.journal = folder / "journal.jsonl"
        self.state_file = folder / "reported.json"
        st = read_json(self.state_file) if self.state_file.exists() else {}
        self.offset: int = st.get("offset", 0)
        self.attempt: int = st.get("attempt", 1)
        self.problem: str | None = None   # refused: repeating will not help
        self.trouble: str | None = None   # temporary: will be repeated
        self._go = threading.Event()
        self._halt = False
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._loop, name="robotdata-report", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def wake(self) -> None:
        self._go.set()

    def stop(self) -> None:
        self._halt = True
        self._go.set()
        self._thread.join(self.ds.http.timeout + 5)

    def flush(self, timeout: float) -> bool:
        size = self.journal.stat().st_size if self.journal.exists() else 0
        self._go.set()
        with self._cond:
            self._cond.wait_for(lambda: self.offset >= size or self.problem is not None, timeout)
        return self.offset >= size

    def _loop(self) -> None:
        failures = 0
        while not self._halt and self.problem is None:
            self._go.clear()
            try:
                more = self._send_some()
                failures, self.trouble = 0, None
                if not more:
                    self._go.wait(5)
            except Transient as e:
                failures += 1
                self.trouble = str(e)
                wait = random.uniform(0.5, min(30.0, 2.0 ** failures))
                deadline = time.monotonic() + max(wait, min(e.retry_after or 0, 60))
                while not self._halt and time.monotonic() < deadline:
                    time.sleep(0.05)
            except Exception as e:  # noqa: BLE001 - reporting must never stop training
                self.problem = str(e) or type(e).__name__
                warnings.warn(f"the server refused the report of this run ({self.problem}). "
                              "Training goes on; the journal on disk is complete", stacklevel=2)
        with self._cond:
            self._cond.notify_all()

    def _send_some(self) -> bool:
        """One call's worth of journal. False when there is nothing left."""
        if not self.journal.exists():
            return False
        items: list[dict[str, Any]] = []
        end, size = self.offset, 0
        with open(self.journal, "rb") as f:
            f.seek(self.offset)
            for line in f:
                if not line.endswith(b"\n"):
                    break  # still being written
                e = json.loads(line)
                item = self._item(e)
                if item is not None:
                    items.append(item)
                    size += len(line)
                    end += len(line)
                    if len(items) >= BATCH_ITEMS or size >= BATCH_BYTES:
                        break
                    continue
                call = self._single(e)
                if call is not None:
                    if items:
                        break  # first what came before it
                    call()
                    end += len(line)
                    break
                end += len(line)
        if items:
            self.ds.call("POST", f"/runs/{self.server_id}/confirmations", {"items": items},
                         tries=1)
        if end == self.offset:
            return False
        atomic_write_json(self.state_file, {"offset": end, "attempt": self.attempt})
        with self._cond:
            self.offset = end
            self._cond.notify_all()
        return True

    def _item(self, e: dict[str, Any]) -> dict[str, Any] | None:
        kind = e["event"]
        if kind == "read":
            return {"kind": "read", "number": e["number"], "epoch": e["epoch"],
                    "attempt": self.attempt, "samples": e["ranges"]}
        if kind in ("used", "step_skipped"):
            return {"kind": "step", "number": e["step"], "epoch": e["epoch"],
                    "attempt": self.attempt, "samples": e.get("batch") or e["ranges"],
                    "status": "applied" if kind == "used" else "skipped",
                    "metrics": e.get("metrics")}
        return None

    def _single(self, e: dict[str, Any]) -> Callable[[], None] | None:
        run = f"/runs/{self.server_id}"
        if e["event"] == "epoch_begin":
            return lambda: self.ds.call("PUT", f"{run}/epochs/{e['epoch']}",
                                        {"offline_snapshot_id": e["snapshot_id"]}, tries=1)
        if e["event"] == "epoch_end":
            return lambda: self.ds.call("PUT", f"{run}/epochs/{e['epoch']}/result", {
                "metrics": e.get("metrics") or {}, "checkpoint": e.get("checkpoint"),
                "checkpoint_sha256": e.get("checkpoint_sha256")}, tries=1)
        if e["event"] == "rollback":
            def resume() -> None:
                self.ds.call("POST", f"{run}/resume", {
                    "after_step": e["step"], "after_read": e["reads"] - 1, "epoch": e["epoch"],
                    "attempt": self.attempt + 1}, tries=1)
                self.attempt += 1
            return resume
        return None
