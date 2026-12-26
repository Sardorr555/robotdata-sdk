"""Camera streams (spec §08): recording, reading frames by time, one video per attempt.

A recorded camera `top` is kept as two streams of parts next to the steps:

    parts/cam.top-000000.mp4          2 s of video that can be decoded on its own
    parts/cam.top.idx-000000.parquet  one row per frame: number, time, place in the video

The index is the truth about time: `t_ns` is on the clock of the steps, `frame` counts every
frame the camera offered, so a hole in the numbers is a lost frame. Nothing is interpolated.

Encoding and decoding need PyAV: pip install 'robotdata-sdk[video]'. Without it steps are still
recorded, and archives with video can be verified, sent and read (all but the pictures).
"""

from __future__ import annotations

import os
import queue
import re
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from robotdata_sdk._util import fsync_dir, sha256_file
from robotdata_sdk.storage import (
    PART_MAX_BYTES,
    PART_MAX_SECONDS,
    Journal,
    Layout,
    PartInfo,
    is_video_stream,
)

if TYPE_CHECKING:
    from robotdata_sdk.dataset import Episode

CAMERA_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,39}$")
US = Fraction(1, 1_000_000)
MAX_AGE_NS = 50_000_000  # spec §08: an older frame is masked for training
INDEX_SCHEMA = pa.schema([("frame", pa.int64()), ("t_ns", pa.int64()), ("part_no", pa.int32()),
                          ("pos", pa.int32()), ("device_ns", pa.int64())])
PixelFormat = Literal["rgb24", "bgr24", "gray"]


def need_av() -> Any:
    try:
        import av
    except ImportError as e:
        raise ImportError("camera video needs: pip install 'robotdata-sdk[video]'") from e
    return av


def video_stream(camera: str) -> str:
    return f"cam.{camera}"


def index_stream(camera: str) -> str:
    return f"cam.{camera}.idx"


@dataclass(frozen=True)
class Camera:
    """How one camera is recorded.

    ``clock="host"``: frame times come from the same clock as the steps (or are taken on
    arrival). ``clock="device"``: the camera stamps frames itself; give ``offset_ns`` so that
    device time + offset = time of the steps. Without the offset the stream is kept on its
    arrival time and marked as not synchronised.
    """

    fps: float = 30.0                       # nominal rate, used to tell lost frames
    crf: int = 23                           # quality of H.264: lower is better and larger
    pixel_format: PixelFormat = "rgb24"     # "bgr24" for OpenCV
    clock: Literal["host", "device"] = "host"
    offset_ns: int | None = None
    max_queue: int = 60                     # frames waiting for the encoder
    preset: str = "veryfast"

    def __post_init__(self) -> None:
        if not 0 < self.fps <= 1000:
            raise ValueError("fps must be between 0 and 1000")
        if self.clock not in ("host", "device"):
            raise ValueError("clock must be 'host' or 'device'")

    @property
    def synced(self) -> bool:
        return self.clock == "host" or self.offset_ns is not None


# --------------------------------------------------------------------------- encoding


class Mp4Writer:
    """H.264 in MP4 with exact frame times in microseconds."""

    def __init__(self, path: Path, width: int, height: int, fps: float, *, crf: int = 23,
                 preset: str = "veryfast"):
        av = need_av()
        self._av = av
        self._out = av.open(str(path), "w", format="mp4",
                            options={"movflags": "faststart",
                                     "video_track_timescale": "1000000"})
        s = self._out.add_stream("libx264", rate=Fraction(fps).limit_denominator(1001))
        cc = s.codec_context
        cc.width, cc.height, cc.pix_fmt = width, height, "yuv420p"
        s.time_base = cc.time_base = US
        cc.gop_size = max(1, round(fps / 2))  # a jump decodes half a second
        cc.max_b_frames = 0
        cc.options = {"preset": preset, "crf": str(crf), "tune": "zerolatency"}
        self._s = s
        self.bytes = 0

    def add(self, image: np.ndarray, t_us: int, fmt: str = "rgb24") -> None:
        f = self._av.VideoFrame.from_ndarray(image, format=fmt)
        f.pts, f.time_base = t_us, US
        self._mux(self._s.encode(f))

    def _mux(self, packets: Iterable[Any]) -> None:
        for p in packets:
            self.bytes += p.size
            self._out.mux(p)

    def close(self) -> None:
        self._mux(self._s.encode(None))
        self._out.close()

    def abort(self) -> None:
        try:
            self._out.close()
        except Exception:  # noqa: BLE001 - the file is thrown away anyway
            pass


class _OpenPart:
    def __init__(self, tmp: Path, w: Mp4Writer, now: float):
        self.tmp, self.w, self.opened_at = tmp, w, now
        self.rows: list[tuple[int, int, int | None]] = []


class CameraWriter:
    """One encoder thread per camera. The control loop only copies a frame into a queue."""

    def __init__(self, layout: Layout, journal: Journal, name: str, cam: Camera,
                 on_part: Callable[[PartInfo], None], on_error: Callable[[str], None]):
        need_av()
        self.layout, self.journal, self.name, self.cam = layout, journal, name, cam
        self.on_part, self.on_error = on_part, on_error
        self.size: tuple[int, int] | None = None
        self.results: dict[str, list[PartInfo]] = {}
        self._q: queue.Queue[tuple] = queue.Queue()
        self._waiting = 0
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name=f"robotdata-cam-{name}",
                                        daemon=True)
        self._thread.start()

    # called by the control loop
    def offer(self, ep: str, frame: int, t_ns: int, device_ns: int | None, image: Any) -> bool:
        with self._lock:
            if self._waiting >= self.cam.max_queue:
                return False
            self._waiting += 1
        self._q.put(("frame", ep, frame, t_ns, device_ns, np.array(image, copy=True)))
        return True

    def end(self, ep: str, done: threading.Event) -> None:
        self._q.put(("end", ep, done))

    def flush(self) -> threading.Event:
        done = threading.Event()
        self._q.put(("flush", done))
        return done

    def stop(self) -> None:
        self._q.put(("stop",))

    def join(self, timeout: float | None) -> None:
        self._thread.join(timeout)

    # the encoder thread
    def _run(self) -> None:
        open_: dict[str, _OpenPart] = {}
        parts: dict[str, list[PartInfo]] = {}
        number: dict[str, int] = {}

        def close(ep: str) -> None:
            p = open_.pop(ep, None)
            if p is None:
                return
            n = number.get(ep, 0)
            number[ep] = n + 1
            for info in self._finish(ep, n, p):
                parts.setdefault(ep, []).append(info)

        while True:
            try:
                msg = self._q.get(timeout=0.2)
            except queue.Empty:
                msg = None
            now = time.monotonic()
            try:
                if msg is not None and msg[0] == "frame":
                    _, ep, frame, t_ns, device_ns, image = msg
                    with self._lock:
                        self._waiting -= 1
                    p = open_.get(ep)
                    if p is None:
                        p = open_[ep] = self._open(ep, number.get(ep, 0), image, now)
                    if self.cam.pixel_format == "gray" and image.ndim == 3:
                        image = image[..., 0]
                    p.w.add(image, (t_ns - (p.rows[0][1] if p.rows else t_ns)) // 1000,
                            self.cam.pixel_format)
                    p.rows.append((frame, t_ns, device_ns))
                elif msg is not None and msg[0] == "end":
                    close(msg[1])
                    number.pop(msg[1], None)
                    self.results[msg[1]] = parts.pop(msg[1], [])
                    msg[2].set()
                elif msg is not None:  # flush or stop
                    for ep in list(open_):
                        close(ep)
                    if msg[0] == "stop":
                        return
                    msg[1].set()
                for ep, p in list(open_.items()):
                    if now - p.opened_at >= PART_MAX_SECONDS or p.w.bytes >= PART_MAX_BYTES:
                        close(ep)
            except Exception as e:  # noqa: BLE001 - steps go on; the hole stays visible
                self.on_error(f"camera {self.name}: {type(e).__name__}: {e}")
                if msg is None:
                    continue
                if msg[0] == "frame" and (bad := open_.pop(msg[1], None)):
                    bad.w.abort()
                    bad.tmp.unlink(missing_ok=True)
                if msg[0] == "end":
                    self.results[msg[1]] = parts.pop(msg[1], [])
                    msg[2].set()
                if msg[0] == "flush":
                    msg[1].set()
                if msg[0] == "stop":
                    return

    def _open(self, ep: str, n: int, image: np.ndarray, now: float) -> _OpenPart:
        final = self.layout.part_file(ep, video_stream(self.name), n)
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_name(f".{final.name}.tmp")
        h, w = image.shape[:2]
        return _OpenPart(tmp, Mp4Writer(tmp, w, h, self.cam.fps, crf=self.cam.crf,
                                        preset=self.cam.preset), now)

    def _finish(self, ep: str, n: int, p: _OpenPart) -> list[PartInfo]:
        p.w.close()
        rows = p.rows
        out = []
        for stream in (video_stream(self.name), index_stream(self.name)):
            final = self.layout.part_file(ep, stream, n)
            tmp = final.with_name(f".{final.name}.tmp")
            if not is_video_stream(stream):
                pq.write_table(pa.table({
                    "frame": [r[0] for r in rows], "t_ns": [r[1] for r in rows],
                    "part_no": [n] * len(rows), "pos": list(range(len(rows))),
                    "device_ns": [r[2] for r in rows]}, schema=INDEX_SCHEMA), tmp,
                    compression="zstd")
            with open(tmp, "rb+") as f:
                os.fsync(f.fileno())
            os.replace(tmp, final)
            fsync_dir(final.parent)
            info = PartInfo(stream_id=stream, part_no=n, path=self.layout.rel(final),
                            sha256=sha256_file(final), bytes=final.stat().st_size,
                            rows=len(rows), seq_from=rows[0][0], seq_to=rows[-1][0],
                            t_from_ns=rows[0][1], t_to_ns=rows[-1][1])
            self.journal.add_part(ep, info)
            self.on_part(info)
            out.append(info)
        return out


# --------------------------------------------------------------------------- reading


@dataclass
class Frame:
    """`image` is RGB uint8 (height, width, 3); None when there is no frame close enough."""

    image: np.ndarray | None
    t_ns: int | None
    number: int | None = None


class CameraView:
    """One camera of one attempt, whatever it is stored as."""

    def __init__(self, name: str, kind: str, t_ns: np.ndarray, numbers: np.ndarray, *,
                 width: int | None, height: int | None, fps: float | None, synced: bool = True,
                 lost: int = 0, codec: str | None = None):
        self.name, self.kind, self.t_ns, self.numbers = name, kind, t_ns, numbers
        self.width, self.height, self.fps, self.synced = width, height, fps, synced
        self.lost, self.codec = lost, codec
        self._open: dict[Path, _Decoder] | None = None
        self._size: tuple[int, int] | None = None

    def _images(self, idx: list[int]) -> dict[int, np.ndarray]:
        raise NotImplementedError

    def keep_open(self, size: tuple[int, int] | None = None) -> CameraView:
        """For a loader: files stay open between reads, pictures come as (height, width)."""
        self._open, self._size = {}, size
        return self

    def close(self) -> None:
        for d in (self._open or {}).values():
            d.close()
        if self._open:
            self._open = {}

    @contextmanager
    def _file(self, path: Path) -> Iterator[_Decoder]:
        if self._open is None:
            d = _Decoder(path)
            try:
                yield d
            finally:
                d.close()
            return
        if path not in self._open:
            if len(self._open) >= 4:
                self._open.pop(next(iter(self._open))).close()
            self._open[path] = _Decoder(path)
        yield self._open[path]

    def pick(self, t_ns: Iterable[int], mode: Literal["nearest", "last"] = "nearest",
             max_age_ns: int | None = None) -> list[int | None]:
        """Index of the frame for every moment. ``nearest`` is for looking (the earlier one
        when two are equally near); ``last`` is for training: never a frame from the future."""
        out: list[int | None] = []
        ts = self.t_ns
        for t in t_ns:
            i = int(np.searchsorted(ts, t, side="right")) - 1
            if mode == "nearest" and i + 1 < len(ts) and \
                    (i < 0 or int(ts[i + 1]) - t < t - int(ts[i])):
                i += 1
            if i < 0 or (max_age_ns is not None and abs(t - int(ts[i])) > max_age_ns):
                out.append(None)
            else:
                out.append(i)
        return out

    def frames(self, t_ns: Iterable[int], mode: Literal["nearest", "last"] = "nearest",
               max_age_ns: int | None = None) -> list[Frame]:
        idx = self.pick(t_ns, mode, max_age_ns)
        images = self._images(sorted({i for i in idx if i is not None}))
        return [Frame(None, None) if i is None else
                Frame(images.get(i), int(self.t_ns[i]), int(self.numbers[i])) for i in idx]

    def __iter__(self) -> Iterator[Frame]:
        for a in range(0, len(self.t_ns), 32):
            idx = list(range(a, min(a + 32, len(self.t_ns))))
            images = self._images(idx)
            for i in idx:
                yield Frame(images.get(i), int(self.t_ns[i]), int(self.numbers[i]))

    def gaps(self) -> list[dict[str, int]]:
        """Holes: lost numbers, and pauses in which a frame of the camera itself is missing."""
        out = []
        for i in range(1, len(self.t_ns)):
            lost = int(self.numbers[i] - self.numbers[i - 1]) - 1
            dt = int(self.t_ns[i] - self.t_ns[i - 1])
            if lost > 0 or (self.fps and dt > 1.8e9 / self.fps):
                out.append({"after_ns": int(self.t_ns[i - 1]), "before_ns": int(self.t_ns[i]),
                            "lost_frames": lost})
        return out


class _Decoder:
    """Frames of one file by presentation time; goes on decoding when the next one is near."""

    def __init__(self, path: Path):
        self.c = need_av().open(str(path))
        self.s = self.c.streams.video[0]
        self.s.codec_context.thread_type = "AUTO"
        self.it: Iterator[Any] | None = None
        self.ahead: Any = None

    def at(self, sec: float, tol: float, size: tuple[int, int] | None = None
           ) -> np.ndarray | None:
        """The frame nearest to `sec`, at most `tol` away."""
        if self.it is None or self.ahead is None or not -1e-9 <= sec - self.ahead.time < 1.0:
            self.c.seek(max(0, int((sec + tol / 2) / self.s.time_base)), stream=self.s)
            self.it, self.ahead = self.c.decode(self.s), None
        best = self.ahead
        while best is None or best.time < sec + tol:
            f = next(self.it, None)
            if f is None:
                break
            self.ahead = f
            if best is not None and abs(f.time - sec) > abs(best.time - sec):
                break
            best = f
        if best is None or abs(best.time - sec) > tol:
            return None
        h, w = size or (best.height, best.width)
        return best.to_ndarray(format="rgb24", width=w, height=h)

    def close(self) -> None:
        self.c.close()


class _RecordedView(CameraView):
    def __init__(self, ep: Episode, info: dict[str, Any], index: pa.Table):
        super().__init__(info["name"], "camera", index["t_ns"].to_numpy(),
                         index["frame"].to_numpy(), width=info.get("width"),
                         height=info.get("height"), fps=info.get("fps"),
                         synced=info.get("synced", True), lost=info.get("lost", 0),
                         codec=info.get("codec"))
        self.ep, self.part = ep, index["part_no"].to_numpy()
        self.first = {int(p): int(self.t_ns[np.argmax(self.part == p)])
                      for p in np.unique(self.part)}

    def part_path(self, n: int) -> Path:
        return self.ep.dataset.layout.part_file(self.ep.episode_id, video_stream(self.name), n)

    def _images(self, idx: list[int]) -> dict[int, np.ndarray]:
        out: dict[int, np.ndarray] = {}
        for n in sorted({int(self.part[i]) for i in idx}):
            with self._file(self.part_path(n)) as d:
                for i in idx:
                    if self.part[i] == n:
                        a = d.at((int(self.t_ns[i]) - self.first[n]) // 1000 / 1e6, 5e-4,
                                 self._size)
                        if a is not None:
                            out[i] = a
        return out


class _FileView(CameraView):
    """Part of an MP4 from another dataset: frame i belongs to step i."""

    def __init__(self, ep: Episode, st: dict[str, Any], t_ns: np.ndarray):
        shape = st.get("shape") or []
        super().__init__(st["stream_id"], "video", t_ns, np.arange(len(t_ns)),
                         width=shape[1] if len(shape) == 3 else None,
                         height=shape[0] if len(shape) == 3 else None,
                         fps=st.get("fps"), codec=st.get("codec"))
        self.path, self.from_s, self.to_s = _uri(ep, st), st["from_s"], st["to_s"]

    def _images(self, idx: list[int]) -> dict[int, np.ndarray]:
        tol = 0.5 / (self.fps or 30)
        with self._file(self.path) as d:
            got = {i: d.at(self.from_s + int(self.t_ns[i]) / 1e9, tol, self._size) for i in idx}
        return {i: a for i, a in got.items() if a is not None}


class _Hdf5View(CameraView):
    def __init__(self, ep: Episode, st: dict[str, Any], t_ns: np.ndarray):
        shape = st.get("shape") or []
        super().__init__(st["stream_id"], "hdf5_images", t_ns, np.arange(len(t_ns)),
                         width=shape[1] if len(shape) == 3 else None,
                         height=shape[0] if len(shape) == 3 else None, fps=_rate(t_ns))
        self.path, self.inner = _uri(ep, st), st["hdf5_path"]

    def _images(self, idx: list[int]) -> dict[int, np.ndarray]:
        import h5py
        with h5py.File(self.path, "r") as h:
            d = h[self.inner]
            return {i: _resized(_as_rgb(d[i]), self._size) for i in idx if i < d.shape[0]}


def _resized(a: np.ndarray, size: tuple[int, int] | None) -> np.ndarray:
    if size is None or a.shape[:2] == size:
        return a
    f = need_av().VideoFrame.from_ndarray(np.ascontiguousarray(a), format="rgb24")
    return f.to_ndarray(format="rgb24", width=size[1], height=size[0])


def _as_rgb(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    if a.ndim == 1:  # an encoded JPEG or PNG, padded with zeros
        import io

        from PIL import Image
        return np.asarray(Image.open(io.BytesIO(a.astype(np.uint8).tobytes())).convert("RGB"))
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[2] not in (1, 3):
        a = a.transpose(1, 2, 0)
    if a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8) if a.dtype.kind == "f" else \
            a.astype(np.uint8)
    if a.ndim == 2:
        a = a[..., None]
    return np.repeat(a, 3, axis=2) if a.shape[2] == 1 else a[..., :3]


def _rate(t_ns: np.ndarray) -> float | None:
    return round(1e9 / float(np.median(np.diff(t_ns))), 3) if len(t_ns) > 1 else None


def _uri(ep: Episode, st: dict[str, Any]) -> Path:
    p = Path(st["uri"])
    return p if p.is_absolute() else ep.dataset.root / p


def cameras(ep: Episode) -> dict[str, CameraView]:
    """All cameras of an attempt, recorded or imported."""
    m = ep.manifest
    if m is None:
        return _unfinished(ep)
    out: dict[str, CameraView] = {}
    for info in m.get("cameras", []):
        paths = [ep.dataset.root / p["path"] for p in m["parts"]
                 if p["stream_id"] == index_stream(info["name"])]
        tb = pa.concat_tables([pq.read_table(p) for p in paths]) if paths \
            else INDEX_SCHEMA.empty_table()
        out[info["name"]] = _RecordedView(ep, info, tb)
    if m.get("streams"):
        t = np.asarray(ep.read(columns=["t_ns"])["t_ns"].to_pylist(), dtype=np.int64)
        for st in m["streams"]:
            out[st["stream_id"]] = (_FileView if st["kind"] == "video" else _Hdf5View)(ep, st, t)
    return out


def contact_sheet(views: dict[str, CameraView], t_ns: list[int], *, width: int = 320,
                  plain: bool = False) -> bytes:
    """Frames of several cameras at the same moments as one JPEG, for somebody who looks at
    pictures and not at a player (an AI, a report). Rows are cameras."""
    import io

    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.load_default(14)
    rows = []
    for name, v in views.items():
        near = max(MAX_AGE_NS, round(1.5e9 / (v.fps or 30)))
        got = v.frames(t_ns, "nearest", near)
        rows.append((name, max(2, round(width * (v.height or 3) / (v.width or 4))), got))
    head = 0 if plain else 20
    im = Image.new("RGB", (width * len(t_ns) + 4 * (len(t_ns) - 1),
                           sum(h + head for _, h, _ in rows)), "white")
    d = ImageDraw.Draw(im)
    y = 0
    for name, h, got in rows:
        for k, (t, f) in enumerate(zip(t_ns, got, strict=True)):
            x = k * (width + 4)
            if not plain:
                d.text((x + 2, y + 2), f"{name}  {t / 1e9:.2f} s", fill="#17212b", font=font)
            if f.image is None:
                d.rectangle([x, y + head, x + width - 1, y + head + h - 1], fill="#f3dcde")
                d.text((x + 8, y + head + 8), "no frame", fill="#a81f2a", font=font)
            else:
                im.paste(Image.fromarray(f.image).resize((width, h), Image.BILINEAR),
                         (x, y + head))
        y += h + head
    out = io.BytesIO()
    im.save(out, "JPEG", quality=80)
    return out.getvalue()


def _unfinished(ep: Episode) -> dict[str, CameraView]:
    """An attempt that is still being recorded or was cut off: the parts that are here, up to
    the first missing one."""
    folder = ep.dataset.layout.episode_dir(ep.episode_id) / "parts"
    out: dict[str, CameraView] = {}
    for first in sorted(folder.glob("cam.*.idx-000000.parquet")):
        name = first.name[len("cam."):-len(".idx-000000.parquet")]
        tables = []
        for n in range(1_000_000):
            idx = ep.dataset.layout.part_file(ep.episode_id, index_stream(name), n)
            if not idx.exists() or not ep.dataset.layout.part_file(
                    ep.episode_id, video_stream(name), n).exists():
                break
            tables.append(pq.read_table(idx))
        if tables:
            tb = pa.concat_tables(tables)
            f = tb["frame"].to_numpy()
            out[name] = _RecordedView(ep, {
                "name": name, "codec": "h264", "fps": _rate(tb["t_ns"].to_numpy()),
                "lost": int(f[-1] - f[0] + 1 - len(f))}, tb)
    return out


# --------------------------------------------------------------------------- one video per attempt

BROWSER_CODECS = {"h264": ("yuv420p", "yuvj420p"), "av1": ("yuv420p",), "vp9": ("yuv420p",)}


def write_episode_video(view: CameraView, out: Path) -> dict[str, Any]:
    """One MP4 of the attempt for a player. Its time 0 is the camera's first frame
    (`start_ns`); every frame keeps its own time, lost ones leave a pause. Parts are joined
    without encoding them again where a browser can play them."""
    if not len(view.t_ns):
        raise ValueError(f"camera {view.name} has no frames")
    start = int(view.t_ns[0])
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        done = _join(view, tmp, start) if isinstance(view, _RecordedView) else \
            _cut(view, tmp, start) if isinstance(view, _FileView) else False
        if not done:
            w = None
            for f in view:
                if f.image is None:
                    continue
                img = f.image[: f.image.shape[0] // 2 * 2, : f.image.shape[1] // 2 * 2]
                if w is None:
                    w = Mp4Writer(tmp, img.shape[1], img.shape[0], view.fps or 30)
                w.add(np.ascontiguousarray(img), (f.t_ns - start) // 1000)
            if w is None:
                raise ValueError(f"no frame of camera {view.name} can be decoded")
            w.close()
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    return {"start_ns": start, "copied": bool(done), "bytes": out.stat().st_size}


def _open_out(av: Any, path: Path) -> Any:
    return av.open(str(path), "w", format="mp4", options={
        "movflags": "faststart", "video_track_timescale": "1000000"})


def _join(view: _RecordedView, out: Path, start: int) -> bool:
    av = need_av()
    o = _open_out(av, out)
    dst = None
    for n in sorted(view.first):
        with av.open(str(view.part_path(n))) as c:
            src = c.streams.video[0]
            if dst is None:
                dst = o.add_stream_from_template(src, opaque=True)
            shift = (view.first[n] - start) // 1000
            for p in c.demux(src):
                if p.dts is None:
                    continue
                t = round(p.pts * p.time_base / US) + shift
                p.stream, p.time_base, p.pts, p.dts = dst, US, t, t
                o.mux(p)
    o.close()
    return True


def _cut(view: _FileView, out: Path, start: int) -> bool:
    """Copy the attempt's piece when it begins with a key frame of its own; otherwise it is
    encoded again, so that no frame of a neighbouring attempt comes along."""
    av = need_av()
    a, b = view.from_s + start / 1e9, view.from_s + int(view.t_ns[-1]) / 1e9
    half = 0.5 / (view.fps or 30)
    with av.open(str(view.path)) as c:
        src = c.streams.video[0]
        ctx = src.codec_context
        if ctx.pix_fmt not in BROWSER_CODECS.get(ctx.name.replace("libdav1d", "av1"), ()):
            return False
        c.seek(max(0, int((a + half) / src.time_base)), stream=src)
        o = dst = None
        for p in c.demux(src):
            if p.pts is None:
                continue
            t = float(p.pts * p.time_base)
            if o is None:
                if not p.is_keyframe or abs(t - a) > half or p.pts != p.dts:
                    return False
                o = _open_out(av, out)
                dst = o.add_stream_from_template(src, opaque=True)
            if t > b + half:
                break
            if p.pts != p.dts:  # frames out of order: cutting would need care, encode instead
                o.close()
                return False
            u = max(0, round((t - a) * 1e6))
            p.stream, p.time_base, p.pts, p.dts = dst, US, u, u
            o.mux(p)
        if o is None:
            return False
        o.close()
    return True


__all__ = ["Camera", "CameraView", "Frame", "Mp4Writer", "cameras", "contact_sheet",
           "write_episode_video"]
