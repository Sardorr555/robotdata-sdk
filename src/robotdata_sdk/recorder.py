"""Recorder: non-blocking capture of robot or simulator steps into a local archive (spec §07, §09).

The control loop never waits for disk or network. ``try_log`` copies the step, puts it in a
bounded in-memory queue and returns ``"accepted"`` or ``"dropped"``. A background thread writes
parts to disk. Counters keep the three levels apart: accepted (in memory), durable (on disk) and
dropped (rejected on overflow).

Thread model: one thread calls the episode/step methods; the writer is internal.
"""

from __future__ import annotations

import queue
import shutil
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from robotdata_sdk._util import (
    atomic_write_json,
    monotonic_ns,
    new_id,
    read_json,
    utc_now_iso,
)
from robotdata_sdk._version import __version__
from robotdata_sdk.schema import MODES, OUTCOMES, SPLITS, SchemaError, SourceSchema
from robotdata_sdk.storage import (
    Journal,
    Layout,
    PartWriter,
    save_schema,
    write_manifest,
)

LogResult = Literal["accepted", "dropped"]
DEFAULT_MAX_QUEUE = 4096


@dataclass
class _OpenEpisode:
    meta: dict[str, Any]
    start_ns: int
    next_seq: int = 0
    dropped: int = 0


@dataclass
class RecorderStatus:
    accepted: int
    dropped: int
    durable_rows: int
    durable_parts: int
    queued: int
    open_episode: str | None
    disk_free_bytes: int
    errors: list[str] = field(default_factory=list)


class Recorder:
    """Write episodes from one source into a local archive folder."""

    def __init__(self, root: str | Path, source: str, schema: SourceSchema | str | Path | None,
                 *, max_queue: int = DEFAULT_MAX_QUEUE, project_id: str = "local",
                 dataset_id: str = "default", session_id: str | None = None,
                 robot_id: str | None = None, sim_id: str | None = None):
        self.layout = Layout(root)
        self.layout.init()
        self.source_id = source
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.session_id = session_id or new_id()
        self.robot_id = robot_id
        self.sim_id = sim_id
        self.max_queue = max_queue
        self.schema: SourceSchema | None = None
        if schema is not None:
            self.set_schema(schema)

        # One recorder per source at a time: episodes this source left open were cut off.
        self.recovered = recover_incomplete(self.layout, source_id=source)
        self._journal = Journal(self.layout.journal)
        self._q: queue.Queue[tuple] = queue.Queue()
        self._pending = 0
        self._pending_lock = threading.Lock()
        self._accepted = 0
        self._dropped = 0
        self._durable_rows = 0
        self._durable_parts = 0
        self._errors: list[str] = []
        self._episode: _OpenEpisode | None = None
        self._closed = False
        self._writer = threading.Thread(target=self._run_writer, name="robotdata-writer",
                                        daemon=True)
        self._writer.start()

    # -- construction helpers ---------------------------------------------
    @classmethod
    def local(cls, root: str | Path, source: str, schema: SourceSchema | str | Path | None = None,
              **kwargs: Any) -> Recorder:
        """Offline recorder. No account, no network (spec §13)."""
        return cls(root, source, schema, **kwargs)

    def set_schema(self, schema: SourceSchema | str | Path) -> None:
        if not isinstance(schema, SourceSchema):
            schema = SourceSchema.load(schema)
        if self._episode_open():
            raise RuntimeError("cannot change schema while an episode is open")
        self.schema = schema
        save_schema(self.layout, self.source_id, schema)

    def wrap_gymnasium(self, env: Any, task: str, mode: str = "train_rollout", *,
                       policy_id: str | None = None, success_key: str | None = None,
                       split: str = "train") -> Any:
        """Record every reset/step of a single Gymnasium env. Infers the schema if unset."""
        from robotdata_sdk.gym import RecordingWrapper

        return RecordingWrapper(env, self, task=task, mode=mode, policy_id=policy_id,
                                success_key=success_key, split=split)

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # -- episodes ----------------------------------------------------------
    def start_episode(self, task: str, mode: str = "train_rollout", *,
                      episode_id: str | None = None, split: str = "train",
                      policy_id: str | None = None, policy_hash: str | None = None,
                      origin_id: str | None = None, extra: dict[str, Any] | None = None) -> str:
        """Open an episode. Re-starting the open episode's id is a no-op (no duplicate).
        Starting a new one while another is open closes the old one as interrupted."""
        self._check_open()
        if self.schema is None:
            raise SchemaError("recorder has no schema; pass schema= or call set_schema()")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        if mode == "train_rollout" and not (policy_id or policy_hash):
            raise ValueError("autonomous episodes need policy_id or policy_hash (spec §08)")
        if self._episode is not None:
            if episode_id is not None and episode_id == self._episode.meta["episode_id"]:
                return episode_id
            self.end_episode(outcome="unknown", end_reason="interrupted")
        ep_id = episode_id or new_id()
        if self.layout.episode_file(ep_id).exists():
            raise ValueError(f"episode {ep_id} already exists in this archive")
        meta = {
            "episode_id": ep_id,
            "project_id": self.project_id,
            "dataset_id": self.dataset_id,
            "session_id": self.session_id,
            "source_id": self.source_id,
            "robot_id": self.robot_id,
            "sim_id": self.sim_id,
            "schema_hash": self.schema.schema_hash,
            "task": task,
            "mode": mode,
            "split": split,
            "policy_id": policy_id,
            "policy_hash": policy_hash,
            "origin_id": origin_id or ep_id,
            "started_at_utc": utc_now_iso(),
            "clock_id": "host-monotonic",
            "sdk_version": __version__,
            "status": "recording",
            "end_reason": None,
            "outcome": None,
            "extra": extra or {},
        }
        self._episode = _OpenEpisode(meta=meta, start_ns=monotonic_ns())
        self._q.put(("start", dict(meta)))
        return ep_id

    def try_log(self, step: dict[str, Any], t_ns: int | None = None) -> LogResult:
        """Queue one step without blocking. Returns "accepted" or "dropped".

        ``step`` keys: observation (array or dict of arrays), action_sent, action_pred,
        action_source, intervention, reward, discount, terminated, truncated, is_last.
        """
        ep = self._episode
        if ep is None:
            raise RuntimeError("no open episode; call start_episode() first")
        if t_ns is None:
            t_ns = monotonic_ns() - ep.start_ns
        # Validate and copy first: a malformed step raises SchemaError and consumes no seq.
        row = self.schema.coerce_step(step)
        seq = ep.next_seq
        ep.next_seq += 1
        with self._pending_lock:
            if self._pending >= self.max_queue:
                self._dropped += 1
                ep.dropped += 1
                return "dropped"
            self._pending += 1
        row["seq"] = seq
        row["t_ns"] = int(t_ns)
        self._accepted += 1
        self._q.put(("step", ep.meta["episode_id"], row))
        return "accepted"

    def log(self, step: dict[str, Any], t_ns: int | None = None) -> LogResult:
        return self.try_log(step, t_ns)

    def end_episode(self, outcome: str = "unknown", end_reason: str = "ended") -> str | None:
        if self._episode is None:
            return None
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        ep = self._episode
        self._episode = None
        self._q.put(("end", ep.meta["episode_id"], outcome, end_reason, ep.next_seq, ep.dropped))
        return ep.meta["episode_id"]

    def _episode_open(self) -> bool:
        return getattr(self, "_episode", None) is not None

    # -- status / flush / close -------------------------------------------
    def status(self) -> RecorderStatus:
        return RecorderStatus(
            accepted=self._accepted,
            dropped=self._dropped,
            durable_rows=self._durable_rows,
            durable_parts=self._durable_parts,
            queued=self._pending,
            open_episode=self._episode.meta["episode_id"] if self._episode else None,
            disk_free_bytes=shutil.disk_usage(self.layout.root).free,
            errors=list(self._errors),
        )

    def flush(self, timeout: float | None = 10.0) -> int:
        """Write everything queued so far to disk. Returns rows still pending (0 = done)."""
        self._check_open()
        done = threading.Event()
        self._q.put(("flush", done))
        done.wait(timeout)
        return self._pending

    def close(self, timeout: float | None = 30.0) -> int:
        """Close any open episode as interrupted, flush and stop the writer."""
        if self._closed:
            return self._pending
        if self._episode is not None:
            self.end_episode(outcome="unknown", end_reason="closed")
        self._q.put(("stop",))
        self._writer.join(timeout)
        self._closed = True
        self._journal.close()
        if self._errors:
            warnings.warn(f"robotdata writer reported {len(self._errors)} error(s); first: "
                          f"{self._errors[0]}", RuntimeWarning, stacklevel=2)
        return self._pending

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("recorder is closed")

    # -- writer thread -----------------------------------------------------
    def _run_writer(self) -> None:
        writers: dict[str, PartWriter] = {}
        metas: dict[str, dict[str, Any]] = {}

        def write_part(ep_id: str) -> None:
            info = writers[ep_id].write()
            if info is not None:
                self._journal.add_part(ep_id, info)
                self._durable_parts += 1
                self._durable_rows += info.rows

        while True:
            try:
                msg = self._q.get(timeout=0.2)
            except queue.Empty:
                msg = None
            now = time.monotonic()
            try:
                if msg is None:
                    pass
                elif msg[0] == "start":
                    meta = msg[1]
                    metas[meta["episode_id"]] = meta
                    writers[meta["episode_id"]] = PartWriter(self.layout, meta["episode_id"],
                                                             self.schema)
                    atomic_write_json(self.layout.episode_file(meta["episode_id"]), meta)
                elif msg[0] == "step":
                    _, ep_id, row = msg
                    writers[ep_id].add(row, now)
                    with self._pending_lock:
                        self._pending -= 1
                elif msg[0] == "end":
                    _, ep_id, outcome, end_reason, seq_count, dropped = msg
                    write_part(ep_id)
                    meta = metas.pop(ep_id)
                    meta.update(status="ready", outcome=outcome, end_reason=end_reason,
                                ended_at_utc=utc_now_iso(), dropped_steps=dropped)
                    write_manifest(self.layout, meta, writers.pop(ep_id).parts, seq_count,
                                   dropped)
                    atomic_write_json(self.layout.episode_file(ep_id), meta)
                elif msg[0] == "flush":
                    for ep_id in list(writers):
                        write_part(ep_id)
                    msg[1].set()
                elif msg[0] == "stop":
                    for ep_id in list(writers):
                        write_part(ep_id)
                    return
                for ep_id, w in writers.items():
                    if w.due(now):
                        write_part(ep_id)
            except Exception as e:  # keep the control loop alive; surface via status()
                if len(self._errors) < 100:
                    self._errors.append(f"{type(e).__name__}: {e}")
                if msg is not None and msg[0] == "step":
                    with self._pending_lock:
                        self._pending -= 1
                if msg is not None and msg[0] == "stop":
                    return
                if msg is not None and msg[0] == "flush":
                    msg[1].set()


def recover_incomplete(layout: Layout, source_id: str | None = None) -> list[str]:
    """After a crash: mark episodes that never got a manifest as incomplete (spec §09).

    Durable parts stay readable. Leftover temp files from an interrupted write are removed.
    """
    recovered = []
    for ep_id in layout.episode_ids():
        ep_file = layout.episode_file(ep_id)
        meta = read_json(ep_file)
        if source_id is not None and meta.get("source_id") != source_id:
            continue
        if meta.get("status") == "recording" and not layout.manifest_file(ep_id).exists():
            parts_dir = layout.episode_dir(ep_id) / "parts"
            if parts_dir.exists():
                for tmp in parts_dir.glob(".*.tmp"):
                    tmp.unlink(missing_ok=True)
            meta.update(status="incomplete", end_reason="crashed", outcome="unknown",
                        reason_code="MISSING_PART")
            atomic_write_json(ep_file, meta)
            recovered.append(ep_id)
    return recovered
