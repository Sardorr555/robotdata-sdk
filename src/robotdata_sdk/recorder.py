"""Recorder: non-blocking capture of robot or simulator steps into a local archive (spec §07, §09).

The control loop never waits for disk or network. ``try_log`` copies the step, puts it in a
bounded in-memory queue and returns ``"accepted"`` or ``"dropped"``. A background thread writes
parts to disk. Counters keep the three levels apart: accepted (in memory), durable (on disk) and
dropped (rejected on overflow).

Thread model: one thread calls the episode/step methods; the writer is internal.
"""

from __future__ import annotations

import os
import queue
import shutil
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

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

if TYPE_CHECKING:
    from robotdata_sdk.video import Camera

LogResult = Literal["accepted", "dropped"]
DEFAULT_MAX_QUEUE = 4096


@dataclass
class _OpenEpisode:
    meta: dict[str, Any]
    start_ns: int
    next_seq: int = 0
    dropped: int = 0
    t_offset_ns: int = 0                     # caller's clock -> this episode's clock
    losses: list[dict[str, Any]] = field(default_factory=list)
    loss_open: dict[str, Any] | None = None
    cams: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class RecorderStatus:
    accepted: int
    dropped: int
    durable_rows: int
    durable_parts: int
    queued: int
    open_episode: str | None
    disk_free_bytes: int
    storage_used_fraction: float = 0.0
    accepting: bool = True
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    frames: dict[str, dict[str, int]] = field(default_factory=dict)


class Recorder:
    """Write episodes from one source into a local archive folder."""

    def __init__(self, root: str | Path, source: str, schema: SourceSchema | str | Path | None,
                 *, max_queue: int = DEFAULT_MAX_QUEUE, project_id: str = "local",
                 dataset_id: str = "default", session_id: str | None = None,
                 robot_id: str | None = None, sim_id: str | None = None,
                 quota_bytes: int | None = None, quota_warn: float = 0.80,
                 quota_stop: float = 0.95, cameras: dict[str, Camera] | None = None):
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
        self._warnings: list[str] = []
        # Storage quota (spec §09): warn at 80 %, stop taking frames at 95 % (the rest is the
        # reserve for the journal and manifests), resume in a new episode once space is back.
        self.quota_bytes = quota_bytes
        self.quota_warn = quota_warn
        self.quota_stop = quota_stop
        self._used_bytes = _archive_bytes(self.layout.root) if quota_bytes else 0
        self._level = 0.0
        self._level_at = -1.0
        self._quota_warned = False
        self._last_start: dict[str, Any] | None = None
        self._episode: _OpenEpisode | None = None
        self._closed = False
        self._cams: dict[str, Any] = {}
        self._cam_info: dict[str, Camera] = {}
        self._frames: dict[str, dict[str, int]] = {}
        for name, cam in (cameras or {}).items():
            self.add_camera(name, cam)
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

    def attach(self, profile: Any = None, *, task: str, mode: str = "demonstration",
               **episode_kwargs: Any) -> Any:
        """Record a continuous stream without task events: episodes open and close by the
        motion profile (default) or as 60 s technical segments (spec §07)."""
        from robotdata_sdk.auto import AutoRecorder, MotionProfile

        return AutoRecorder(self, profile or MotionProfile(), task=task, mode=mode,
                            **episode_kwargs)

    def add_camera(self, name: str, camera: Camera | None = None) -> None:
        """Record a camera next to the steps (needs the ``video`` extra)."""
        from robotdata_sdk.video import CAMERA_RE, Camera, CameraWriter

        if not CAMERA_RE.match(name):
            raise ValueError("a camera name is up to 40 characters: a-z, 0-9 and _")
        if name in self._cams:
            raise ValueError(f"camera {name} is there already")
        cam = camera or Camera()
        self._cam_info[name] = cam
        self._frames[name] = {"accepted": 0, "dropped": 0, "durable": 0}

        def on_part(info: Any) -> None:
            self._used_bytes += info.bytes
            self._level_at = -1.0
            if not info.stream_id.endswith(".idx"):
                self._frames[name]["durable"] += info.rows

        def on_error(text: str) -> None:
            if len(self._errors) < 100:
                self._errors.append(text)

        self._cams[name] = CameraWriter(self.layout, self._journal, name, cam, on_part, on_error)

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
        self._last_start = {"task": task, "mode": mode, "split": split, "policy_id": policy_id,
                            "policy_hash": policy_hash, "extra": extra}
        if origin_id and origin_id.startswith("session:"):  # segments keep their group
            self._last_start["origin_id"] = origin_id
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
        else:
            t_ns = int(t_ns) - ep.t_offset_ns
        level = self._storage_level()
        if level >= self.quota_stop:
            return self._quota_drop(ep, t_ns, level)
        if ep.loss_open is not None:
            ep = self._quota_resume(ep, t_ns)
            t_ns = 0
        if level >= self.quota_warn and not self._quota_warned:
            self._quota_warned = True
            msg = f"QUOTA_WARNING: storage {level:.0%} full (stops at {self.quota_stop:.0%})"
            self._warnings.append(msg)
            warnings.warn(msg, ResourceWarning, stacklevel=2)
        elif level < self.quota_warn:
            self._quota_warned = False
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

    def try_log_frame(self, camera: str, image: Any, t_ns: int | None = None, *,
                      device_t_ns: int | None = None) -> LogResult:
        """Queue one camera frame without blocking; encoding runs in its own thread.

        ``image``: uint8 array (height, width, 3), or (height, width) for a gray camera, with
        even sides. ``t_ns``: capture time on the clock of the steps; now if left out. A camera
        with ``clock="device"`` passes its own time as ``device_t_ns``. A frame the encoder
        cannot keep up with is "dropped" and leaves a visible hole. Frames from before the
        episode are ignored."""
        ep = self._episode
        if ep is None:
            raise RuntimeError("no open episode; call start_episode() first")
        if camera not in self._cams:
            raise KeyError(f"no camera {camera!r}; name it in Recorder(cameras=...)")
        cam, w = self._cam_info[camera], self._cams[camera]
        shape, gray = getattr(image, "shape", ()), cam.pixel_format == "gray"
        if len(shape) not in ((2, 3) if gray else (3,)) or shape[0] % 2 or shape[1] % 2 or \
                (len(shape) == 3 and shape[2] != (1 if gray else 3)) or \
                str(image.dtype) != "uint8":
            raise SchemaError(f"camera {camera}: need uint8 (height, width"
                              f"{'' if gray else ', 3'}) with even sides, got {shape}")
        if cam.clock == "device" and cam.offset_ns is not None:
            if device_t_ns is None:
                raise ValueError(f"camera {camera} uses its own clock: pass device_t_ns")
            t_ns = int(device_t_ns) + cam.offset_ns
        t = monotonic_ns() - ep.start_ns if t_ns is None else int(t_ns) - ep.t_offset_ns
        if t < 0:
            return "dropped"
        st = ep.cams.setdefault(camera, {"next": 0, "dropped": 0, "last": -1,
                                         "size": tuple(shape[:2])})
        if st["size"] != tuple(shape[:2]):
            raise SchemaError(f"camera {camera} changed its size within an episode")
        number = st["next"]
        st["next"] += 1
        ok = t > st["last"] and ep.loss_open is None and self._storage_level() < self.quota_stop
        if ok and w.offer(ep.meta["episode_id"], number, t, device_t_ns, image):
            st["last"] = t
            self._frames[camera]["accepted"] += 1
            return "accepted"
        if t <= st["last"] and len(self._warnings) < 100:
            self._warnings.append(f"camera {camera}: a frame is not later than the one before")
        st["dropped"] += 1
        self._frames[camera]["dropped"] += 1
        return "dropped"

    def log(self, step: dict[str, Any], t_ns: int | None = None) -> LogResult:
        return self.try_log(step, t_ns)

    # -- storage quota -------------------------------------------------------
    def _storage_level(self) -> float:
        """Fraction of storage in use: the archive quota and the disk, re-read every 0.25 s."""
        now = time.monotonic()
        if now - self._level_at >= 0.25:
            du = shutil.disk_usage(self.layout.root)
            # like df: space reserved by the system or held back by a volume limit is neither
            # used nor free, and must not stop a recording while free space remains
            level = du.used / (du.used + du.free) if du.used + du.free else 1.0
            if self.quota_bytes:
                level = max(level, self._used_bytes / self.quota_bytes)
            self._level, self._level_at = level, now
        return self._level

    def _quota_drop(self, ep: _OpenEpisode, t_ns: int, level: float) -> LogResult:
        if ep.loss_open is None:
            ep.loss_open = {"from_ns": int(t_ns), "reason": "QUOTA_EXCEEDED", "dropped": 0,
                            "level": round(level, 4)}
            msg = (f"QUOTA_EXCEEDED: storage {level:.0%} full; new frames are dropped and the "
                   "loss interval is recorded")
            self._warnings.append(msg)
            warnings.warn(msg, ResourceWarning, stacklevel=3)
        ep.next_seq += 1  # the lost step keeps its place: the gap is visible
        ep.dropped += 1
        ep.loss_open["dropped"] += 1
        self._dropped += 1
        return "dropped"

    def _quota_resume(self, ep: _OpenEpisode, t_ns: int) -> _OpenEpisode:
        """Space is back: close the loss interval, end this episode, continue in a new one."""
        ep.loss_open["to_ns"] = int(t_ns)
        ep.losses.append(ep.loss_open)
        ep.loss_open = None
        args = dict(self._last_start or {})
        self.end_episode(outcome="unknown", end_reason="quota_exceeded")
        self.start_episode(args.pop("task"), **args)
        new = self._episode
        new.t_offset_ns = ep.t_offset_ns + int(t_ns)
        new.start_ns = monotonic_ns()
        return new

    def quota_status(self) -> dict[str, Any]:
        level = self._storage_level()
        return {"used_fraction": level, "warn_at": self.quota_warn, "stop_at": self.quota_stop,
                "accepting": level < self.quota_stop, "archive_bytes": self._used_bytes,
                "quota_bytes": self.quota_bytes}

    def end_episode(self, outcome: str = "unknown", end_reason: str = "ended") -> str | None:
        if self._episode is None:
            return None
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {OUTCOMES}")
        ep = self._episode
        self._episode = None
        if ep.loss_open is not None:  # ended while storage was still full
            ep.loss_open["to_ns"] = None
            ep.losses.append(ep.loss_open)
            ep.loss_open = None
        waits = []
        for name in ep.cams:
            waits.append(threading.Event())
            self._cams[name].end(ep.meta["episode_id"], waits[-1])
        self._q.put(("end", ep.meta["episode_id"], outcome, end_reason, ep.next_seq, ep.dropped,
                     ep.losses, ep.cams, waits))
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
            storage_used_fraction=self._storage_level(),
            accepting=self._storage_level() < self.quota_stop,
            errors=list(self._errors),
            warnings=list(self._warnings),
            frames={k: dict(v) for k, v in self._frames.items()},
        )

    def flush(self, timeout: float | None = 10.0) -> int:
        """Write everything queued so far to disk. Returns rows still pending (0 = done)."""
        self._check_open()
        done = threading.Event()
        cams = [w.flush() for w in self._cams.values()]
        self._q.put(("flush", done))
        for e in (done, *cams):
            e.wait(timeout)
        return self._pending

    def close(self, timeout: float | None = 30.0) -> int:
        """Close any open episode as interrupted, flush and stop the writer."""
        if self._closed:
            return self._pending
        if self._episode is not None:
            self.end_episode(outcome="unknown", end_reason="closed")
        self._q.put(("stop",))
        self._writer.join(timeout)
        for w in self._cams.values():
            w.stop()
        for w in self._cams.values():
            w.join(timeout)
        self._closed = True
        self._journal.close()
        if self._errors:
            warnings.warn(f"robotdata writer reported {len(self._errors)} error(s); first: "
                          f"{self._errors[0]}", RuntimeWarning, stacklevel=2)
        return self._pending

    def _describe(self, cams: dict[str, dict[str, Any]], parts: list[Any]
                  ) -> list[dict[str, Any]]:
        out = []
        for name, st in cams.items():
            cam = self._cam_info[name]
            stored = sum(p.rows for p in parts if p.stream_id == f"cam.{name}")
            out.append({"name": name, "codec": "h264", "width": st["size"][1],
                        "height": st["size"][0], "fps": cam.fps, "frames": stored,
                        "lost": st["next"] - stored, "clock": cam.clock,
                        "offset_ns": cam.offset_ns, "synced": cam.synced})
        return out

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("recorder is closed")

    # -- writer thread -----------------------------------------------------
    def _run_writer(self) -> None:
        writers: dict[str, PartWriter] = {}
        metas: dict[str, dict[str, Any]] = {}
        closing: list[tuple] = []  # ended, but a camera is still encoding its last frames

        def finish(block: bool) -> None:
            for msg in list(closing):
                _, ep_id, outcome, end_reason, seq_count, dropped, losses, cams, waits = msg
                if not all(e.wait(None if block else 0) for e in waits):
                    continue
                closing.remove(msg)
                parts = list(writers.pop(ep_id).parts)
                for name in cams:
                    parts += self._cams[name].results.pop(ep_id, [])
                meta = metas.pop(ep_id)
                meta.update(status="ready", outcome=outcome, end_reason=end_reason,
                            ended_at_utc=utc_now_iso(), dropped_steps=dropped,
                            loss_intervals=losses)
                write_manifest(self.layout, meta, parts, seq_count, dropped,
                               cameras=self._describe(cams, parts))
                atomic_write_json(self.layout.episode_file(ep_id), meta)

        def write_part(ep_id: str) -> None:
            info = writers[ep_id].write()
            if info is not None:
                self._journal.add_part(ep_id, info)
                self._durable_parts += 1
                self._durable_rows += info.rows
                self._used_bytes += info.bytes
                self._level_at = -1.0  # re-check the quota on the next try_log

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
                    write_part(msg[1])
                    closing.append(msg)
                elif msg[0] == "flush":
                    for ep_id in list(writers):
                        write_part(ep_id)
                    finish(block=True)
                    msg[1].set()
                elif msg[0] == "stop":
                    for ep_id in list(writers):
                        write_part(ep_id)
                    finish(block=True)
                    return
                finish(block=False)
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


def _archive_bytes(root: Path) -> int:
    total = 0
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(dirpath, f))
            except OSError:
                pass
    return total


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
                for tmp in parts_dir.glob(".*.tmp"):  # steps and video alike
                    try:
                        tmp.unlink(missing_ok=True)
                    except PermissionError:  # Windows: a virus scanner may still hold it
                        pass
            meta.update(status="incomplete", end_reason="crashed", outcome="unknown",
                        reason_code="MISSING_PART")
            atomic_write_json(ep_file, meta)
            recovered.append(ep_id)
    return recovered
