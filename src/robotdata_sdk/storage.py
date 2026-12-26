"""Local archive layout, part files and the SQLite journal (spec §09, §10).

Archive layout (all paths in manifests are relative, so the folder can be moved)::

    <root>/
      robotdata.json                     archive marker
      journal.sqlite                     part states (local bookkeeping, not needed to read)
      sources/<source_id>/schema.json
      episodes/<episode_id>/episode.json episode metadata and status
      episodes/<episode_id>/parts/steps-000000.parquet
      episodes/<episode_id>/parts/cam.<camera>-000000.mp4 and .idx parts, see video.py
      episodes/<episode_id>/manifest.json  written once the episode is closed
      episodes/<episode_id>/manifest.sha256
"""

from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from robotdata_sdk._util import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    fsync_dir,
    read_json,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from robotdata_sdk._version import __version__
from robotdata_sdk.schema import SourceSchema

ARCHIVE_FORMAT = 1
MARKER = "robotdata.json"
STEPS_STREAM = "steps"

# Part rotation (spec §09): close a part every 2 s or at 16 MiB.
PART_MAX_SECONDS = 2.0
PART_MAX_BYTES = 16 * 1024 * 1024


def is_video_stream(stream_id: str) -> bool:
    """`cam.<name>` holds MP4 parts; everything else (`cam.<name>.idx` too) is Parquet."""
    return stream_id.startswith("cam.") and not stream_id.endswith(".idx")


class Layout:
    def __init__(self, root: str | Path):
        self.root = Path(root)

    @property
    def marker(self) -> Path:
        return self.root / MARKER

    @property
    def journal(self) -> Path:
        return self.root / "journal.sqlite"

    def schema_file(self, source_id: str) -> Path:
        return self.root / "sources" / source_id / "schema.json"

    def episode_dir(self, episode_id: str) -> Path:
        return self.root / "episodes" / episode_id

    def episode_file(self, episode_id: str) -> Path:
        return self.episode_dir(episode_id) / "episode.json"

    def manifest_file(self, episode_id: str) -> Path:
        return self.episode_dir(episode_id) / "manifest.json"

    def manifest_hash_file(self, episode_id: str) -> Path:
        return self.episode_dir(episode_id) / "manifest.sha256"

    def part_file(self, episode_id: str, stream_id: str, part_no: int) -> Path:
        ext = "mp4" if is_video_stream(stream_id) else "parquet"
        return self.episode_dir(episode_id) / "parts" / f"{stream_id}-{part_no:06d}.{ext}"

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def init(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.marker.exists():
            atomic_write_json(self.marker, {
                "format": "robotdata-local-archive",
                "format_version": ARCHIVE_FORMAT,
                "created_at_utc": utc_now_iso(),
                "created_by": f"robotdata-sdk {__version__}",
            })
        (self.root / "episodes").mkdir(exist_ok=True)

    def is_archive(self) -> bool:
        return self.marker.exists()

    def episode_ids(self) -> list[str]:
        d = self.root / "episodes"
        if not d.exists():
            return []
        return sorted(p.name for p in d.iterdir() if (p / "episode.json").exists())


def save_schema(layout: Layout, source_id: str, schema: SourceSchema) -> None:
    path = layout.schema_file(source_id)
    if path.exists():
        existing = SourceSchema.load(path)
        if existing.schema_hash == schema.schema_hash:
            return
        # A source keeps one schema per hash; older one stays next to it.
        old = path.with_name(f"schema-{existing.schema_hash[:12]}.json")
        if not old.exists():
            atomic_write_json(old, existing.to_dict())
    atomic_write_json(path, schema.to_dict())


class Journal:
    """SQLite record of every durable part. Used for recovery and, later, sync."""

    def __init__(self, path: Path):
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS parts (
                episode_id TEXT NOT NULL, stream_id TEXT NOT NULL, part_no INTEGER NOT NULL,
                path TEXT NOT NULL, sha256 TEXT NOT NULL, bytes INTEGER NOT NULL,
                rows INTEGER NOT NULL, seq_from INTEGER, seq_to INTEGER,
                t_from_ns INTEGER, t_to_ns INTEGER,
                state TEXT NOT NULL DEFAULT 'durable', created_at TEXT NOT NULL,
                PRIMARY KEY (episode_id, stream_id, part_no))"""
        )

    def add_part(self, ep: str, info: PartInfo) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO parts VALUES (?,?,?,?,?,?,?,?,?,?,?, 'durable', ?)",
                (ep, info.stream_id, info.part_no, info.path, info.sha256, info.bytes, info.rows,
                 info.seq_from, info.seq_to, info.t_from_ns, info.t_to_ns, utc_now_iso()),
            )

    def parts(self, ep: str) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._db.execute(
                "SELECT stream_id, part_no, path, sha256, bytes, rows, seq_from, seq_to, "
                "t_from_ns, t_to_ns, state FROM parts WHERE episode_id=? "
                "ORDER BY stream_id, part_no",
                (ep,),
            )
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def close(self) -> None:
        with self._lock:
            self._db.close()


@dataclass
class PartInfo:
    stream_id: str
    part_no: int
    path: str
    sha256: str
    bytes: int
    rows: int
    seq_from: int
    seq_to: int
    t_from_ns: int
    t_to_ns: int

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class PartWriter:
    """Buffers rows of one episode stream and writes them as durable Parquet parts."""

    def __init__(self, layout: Layout, episode_id: str, schema: SourceSchema,
                 stream_id: str = STEPS_STREAM):
        self.layout = layout
        self.episode_id = episode_id
        self.stream_id = stream_id
        self.arrow_schema = schema.arrow_schema()
        self.rows: list[dict[str, Any]] = []
        self.approx_bytes = 0
        self.opened_at: float | None = None
        self.next_part = 0
        self.parts: list[PartInfo] = []

    def add(self, row: dict[str, Any], now: float) -> None:
        if not self.rows:
            self.opened_at = now
        self.rows.append(row)
        self.approx_bytes += _approx_row_bytes(row)

    def due(self, now: float) -> bool:
        if not self.rows:
            return False
        return (self.approx_bytes >= PART_MAX_BYTES
                or (self.opened_at is not None and now - self.opened_at >= PART_MAX_SECONDS))

    def write(self) -> PartInfo | None:
        """Write buffered rows as one part: temp file, fsync, atomic rename, hash."""
        if not self.rows:
            return None
        table = pa.table(
            {f.name: pa.array([r.get(f.name) for r in self.rows], type=f.type)
             for f in self.arrow_schema},
            schema=self.arrow_schema,
        )
        final = self.layout.part_file(self.episode_id, self.stream_id, self.next_part)
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_name(f".{final.name}.tmp")
        pq.write_table(table, tmp, compression="zstd")
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        os.replace(tmp, final)
        fsync_dir(final.parent)
        info = PartInfo(
            stream_id=self.stream_id,
            part_no=self.next_part,
            path=self.layout.rel(final),
            sha256=sha256_file(final),
            bytes=final.stat().st_size,
            rows=len(self.rows),
            seq_from=self.rows[0]["seq"],
            seq_to=self.rows[-1]["seq"],
            t_from_ns=self.rows[0]["t_ns"],
            t_to_ns=self.rows[-1]["t_ns"],
        )
        self.parts.append(info)
        self.next_part += 1
        self.rows = []
        self.approx_bytes = 0
        self.opened_at = None
        return info


def _approx_row_bytes(row: dict[str, Any]) -> int:
    n = 64
    for v in row.values():
        nbytes = getattr(v, "nbytes", None)
        n += nbytes if nbytes is not None else 8
    return n


def write_manifest(layout: Layout, episode: dict[str, Any], parts: list[PartInfo],
                   seq_count: int, dropped: int,
                   streams: list[dict[str, Any]] | None = None,
                   cameras: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Final, checksummed list of everything that makes up the episode.

    ``streams`` are external media referenced in place (e.g. imported MP4 files): each entry
    carries its location, size and SHA-256 so a changed source is detected on verify.
    ``cameras`` describe the recorded ``cam.*`` parts: size, rate, frames, lost ones, clock."""
    manifest = {
        "manifest_version": 1,
        "episode_id": episode["episode_id"],
        "source_id": episode["source_id"],
        "schema_hash": episode["schema_hash"],
        "complete": True,
        "end_reason": episode.get("end_reason"),
        "outcome": episode.get("outcome"),
        "steps": {"seq_count": seq_count, "dropped": dropped,
                  "rows": sum(p.rows for p in parts if p.stream_id == STEPS_STREAM)},
        "parts": [p.to_dict() for p in sorted(parts, key=lambda p: (p.stream_id, p.part_no))],
        "streams": sorted(streams or [], key=lambda s: s["stream_id"]),
    }
    if cameras:
        manifest["cameras"] = sorted(cameras, key=lambda c: c["name"])
    data = canonical_json(manifest)
    atomic_write_bytes(layout.manifest_file(episode["episode_id"]), data)
    atomic_write_bytes(layout.manifest_hash_file(episode["episode_id"]),
                       (sha256_bytes(data) + "\n").encode())
    return manifest


def read_manifest(layout: Layout, episode_id: str) -> tuple[dict[str, Any] | None, str | None]:
    """Return (manifest, error_code). error_code is None when the manifest checks out."""
    mf = layout.manifest_file(episode_id)
    if not mf.exists():
        return None, "MISSING_MANIFEST"
    data = mf.read_bytes()
    hf = layout.manifest_hash_file(episode_id)
    if not hf.exists() or hf.read_text().strip() != sha256_bytes(data):
        return read_json(mf), "HASH_MISMATCH"
    return read_json(mf), None
