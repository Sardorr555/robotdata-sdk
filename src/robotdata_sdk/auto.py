"""Automatic episode boundaries when the application sends no task events (spec §07).

Motion profile (defaults for a revolute joint in a demonstration)::

    start  |ω| > 0.05 rad/s for 200 ms   (1 s before the start is kept from a ring buffer)
    stop   |ω| < 0.02 rad/s for 3 s

ω is the largest joint speed: taken from a velocity field when the schema has one, otherwise
the finite difference of the position field between samples. Thresholds are per source and are
stored in every episode they cut. Stopping is not success: these episodes get outcome=unknown.

Segment profile: a continuous stream with neither events nor a detector is cut into technical
60 s segments sharing one session id and one origin group (so the whole session lands in one
split). Segments stay in review until someone decides what they show.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from robotdata_sdk.recorder import LogResult, Recorder

NS = 1_000_000_000


@dataclass(frozen=True)
class MotionProfile:
    start_threshold: float = 0.05     # rad/s
    start_hold_s: float = 0.2
    stop_threshold: float = 0.02      # rad/s
    stop_hold_s: float = 3.0
    preroll_s: float = 1.0
    position_key: str = "state"       # observation field with joint positions
    velocity_key: str | None = None   # observation field with joint velocities, if any
    name: str = "motion-v1"

    def __post_init__(self) -> None:
        if not 0 <= self.stop_threshold < self.start_threshold:
            raise ValueError("need 0 <= stop_threshold < start_threshold")


@dataclass(frozen=True)
class SegmentProfile:
    seconds: float = 60.0
    name: str = "segments-60s"


class AutoRecorder:
    """Feed every sample of a continuous stream; episodes open and close by themselves.

    ``sample(step, t_ns)`` takes the step dict of ``Recorder.try_log`` and a monotonic time in
    ns (any origin). It returns "idle" while no episode is open, else what try_log returned.
    """

    def __init__(self, rec: Recorder, profile: MotionProfile | SegmentProfile, *, task: str,
                 mode: str = "demonstration", **episode_kwargs: Any):
        self.rec = rec
        self.profile = profile
        self.task = task
        self.mode = mode
        self.kwargs = episode_kwargs
        self.episode_ids: list[str] = []
        self._ring: deque[tuple[int, dict[str, Any]]] = deque()
        self._frames: deque[tuple[int, str, Any]] = deque()
        self._open = False
        self._t0 = 0
        self._above_since: int | None = None
        self._still_since: int | None = None
        self._prev: tuple[int, np.ndarray] | None = None

    # -- helpers ---------------------------------------------------------------
    def _speed(self, step: dict[str, Any], t_ns: int) -> float:
        p = self.profile
        obs = step["observation"]
        obs = obs if isinstance(obs, dict) else {p.position_key: obs}
        if p.velocity_key is not None:
            return float(np.max(np.abs(np.asarray(obs[p.velocity_key], dtype=np.float64))))
        q = np.asarray(obs[p.position_key], dtype=np.float64).reshape(-1)
        prev, self._prev = self._prev, (t_ns, q)
        if prev is None or t_ns <= prev[0]:
            return 0.0
        return float(np.max(np.abs(q - prev[1])) / ((t_ns - prev[0]) / NS))

    def _start(self, first_t: int) -> None:
        extra = {"auto_boundary": {"profile": asdict(self.profile),
                                   "kind": type(self.profile).__name__}}
        kw = dict(self.kwargs)
        if isinstance(self.profile, SegmentProfile):
            kw.setdefault("origin_id", f"session:{self.rec.session_id}")
        ep = self.rec.start_episode(self.task, mode=self.mode, extra=extra, **kw)
        self.episode_ids.append(ep)
        self._open = True
        self._t0 = first_t

    def _log(self, step: dict[str, Any], t_ns: int) -> LogResult:
        return self.rec.try_log(step, t_ns=t_ns - self._t0)

    def _end(self, end_reason: str) -> None:
        self.rec.end_episode(outcome="unknown", end_reason=end_reason)
        self._open = False
        self._ring.clear()
        self._frames.clear()
        self._above_since = None
        self._still_since = None

    # -- main entry --------------------------------------------------------------
    def sample(self, step: dict[str, Any], t_ns: int) -> str:
        if isinstance(self.profile, SegmentProfile):
            return self._segment(step, t_ns)
        p = self.profile
        w = self._speed(step, t_ns)
        if not self._open:
            self._ring.append((t_ns, step))
            horizon = t_ns - int((p.preroll_s + p.start_hold_s) * NS) - 1
            while self._ring and self._ring[0][0] < horizon:
                self._ring.popleft()
            if w > p.start_threshold:
                if self._above_since is None:
                    self._above_since = t_ns
                if t_ns - self._above_since >= int(p.start_hold_s * NS):
                    keep_from = self._above_since - int(p.preroll_s * NS)
                    backlog = [(t, s) for t, s in self._ring if t >= keep_from]
                    self._start(backlog[0][0])
                    result = "idle"
                    for t, s in backlog:
                        result = self._log(s, t)
                    self._ring.clear()
                    for t, cam, image in self._frames:
                        if t >= self._t0:
                            self.rec.try_log_frame(cam, image, t_ns=t - self._t0)
                    self._frames.clear()
                    self._still_since = None
                    return result
            else:
                self._above_since = None
            return "idle"
        result = self._log(step, t_ns)
        if w < p.stop_threshold:
            if self._still_since is None:
                self._still_since = t_ns
            if t_ns - self._still_since >= int(p.stop_hold_s * NS):
                self._end("motion_stopped")
        else:
            self._still_since = None
        return result

    def frame(self, camera: str, image: Any, t_ns: int) -> str:
        """A camera frame of the same stream, on the clock of ``sample``. Before the start the
        last second and a bit is kept in memory, like the steps."""
        if self._open:
            return self.rec.try_log_frame(camera, image, t_ns=t_ns - self._t0)
        if isinstance(self.profile, MotionProfile):
            self._frames.append((t_ns, camera, np.array(image, copy=True)))
            keep = int((self.profile.preroll_s + self.profile.start_hold_s) * NS)
            while self._frames and self._frames[0][0] < t_ns - keep:
                self._frames.popleft()
        return "idle"

    def _segment(self, step: dict[str, Any], t_ns: int) -> str:
        if self._open and t_ns - self._t0 >= int(self.profile.seconds * NS):
            self._end("segment")
        if not self._open:
            self._start(t_ns)
        return self._log(step, t_ns)

    def close(self) -> None:
        """Close an open episode at the end of the stream (it did not stop by itself)."""
        if self._open:
            self._end("stream_closed")
