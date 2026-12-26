"""Read a local archive without network and verify it (spec §10, §11, §13)."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from robotdata_sdk._util import read_json, sha256_file
from robotdata_sdk.schema import SourceSchema
from robotdata_sdk.storage import STEPS_STREAM, Layout, is_video_stream, read_manifest


@dataclass
class Issue:
    code: str
    message: str
    path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "path": self.path}


@dataclass
class EpisodeCheck:
    episode_id: str
    status: str  # ready | incomplete | quarantined | recording
    rows: int = 0
    seq_count: int = 0
    dropped: int = 0
    issues: list[Issue] = field(default_factory=list)


class Episode:
    def __init__(self, dataset: Dataset, episode_id: str):
        self.dataset = dataset
        self.episode_id = episode_id
        self.meta: dict[str, Any] = read_json(dataset.layout.episode_file(episode_id))

    def __repr__(self) -> str:
        return (f"Episode({self.episode_id[:8]}, task={self.meta.get('task')!r}, "
                f"status={self.status}, outcome={self.meta.get('outcome')})")

    @property
    def status(self) -> str:
        return self.meta.get("status", "unknown")

    @property
    def manifest(self) -> dict[str, Any] | None:
        m, _ = read_manifest(self.dataset.layout, self.episode_id)
        return m

    @property
    def cameras(self) -> dict:
        """Cameras by name (see video.CameraView): ``ep.cameras["top"].frames([t_ns])``."""
        from robotdata_sdk.video import cameras

        return cameras(self)

    def part_paths(self) -> list[Path]:
        """Parts of the steps from the manifest, or (for incomplete episodes) whatever is
        durable on disk."""
        m = self.manifest
        if m is not None:
            return [self.dataset.root / p["path"] for p in m["parts"]
                    if p["stream_id"] == STEPS_STREAM]
        parts_dir = self.dataset.layout.episode_dir(self.episode_id) / "parts"
        return sorted(parts_dir.glob("steps-*.parquet")) if parts_dir.exists() else []

    def read(self, columns: list[str] | None = None) -> pa.Table:
        tables = [pq.read_table(p, columns=columns) for p in self.part_paths()]
        if not tables:
            schema = self.dataset.schema_for(self.meta["source_id"])
            return schema.arrow_schema().empty_table() if schema else pa.table({})
        return pa.concat_tables(tables)

    def check(self) -> EpisodeCheck:
        return self.dataset.check_episode(self.episode_id)


def _order(ep: Episode) -> tuple:
    """Recording time first; imported episodes keep their order in the source dataset."""
    imp = ep.meta.get("import") or {}
    return (ep.meta.get("started_at_utc") or "", imp.get("import_id") or "",
            imp.get("episode_index", -1), ep.episode_id)


class Dataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.layout = Layout(self.root)
        if not self.layout.is_archive():
            raise FileNotFoundError(f"{self.root} is not a robotdata archive (no robotdata.json)")

    @classmethod
    def open(cls, path: str | Path) -> Dataset:
        return cls(path)

    @staticmethod
    def connect(server: str, dataset_id: str, key: str | None = None, *,
                cache: str | Path | None = None, allow_insecure: bool = False):
        """A dataset on a Team server, read through a local cache (see remote.py).

        The key (trainer or researcher) may come from the ROBOTDATA_KEY variable."""
        from robotdata_sdk.remote import RemoteDataset

        return RemoteDataset(server, dataset_id, key, cache=cache,
                             allow_insecure=allow_insecure)

    dataset_id = "default"

    # -- quality (spec §11) --------------------------------------------------
    @property
    def rule(self):
        from robotdata_sdk.quality import load_rule

        return load_rule(self.root)

    def set_rule(self, rule) -> None:
        from robotdata_sdk.quality import save_rule

        save_rule(self.root, rule)

    def admissions(self, schema_hash: str | None = None) -> dict:
        """Decision per episode (eligible / review / excluded) with reason codes."""
        from robotdata_sdk.quality import evaluate
        from robotdata_sdk.snapshots import latest

        if schema_hash is None:
            cur = latest(self)
            schema_hash = cur.schema_hash if cur else None
        return evaluate(self, schema_hash=schema_hash)

    def decide(self, episode_id: str, decision: str, reason: str, **kw):
        from robotdata_sdk.quality import decide

        return decide(self, episode_id, decision, reason, **kw)

    def revoke(self, episode_id: str, reason: str, **kw) -> None:
        from robotdata_sdk.quality import revoke

        revoke(self, episode_id, reason, **kw)

    # -- snapshots (spec §12) ------------------------------------------------
    def publish(self, **kw):
        from robotdata_sdk.snapshots import publish

        return publish(self, **kw)

    def snapshot(self, snapshot_id: str | None = None):
        """A snapshot by id, or the current latest (None if nothing is published yet)."""
        from robotdata_sdk.snapshots import latest, load

        return load(self, snapshot_id) if snapshot_id else latest(self)

    def snapshots(self) -> list:
        from robotdata_sdk.snapshots import list_snapshots

        return list_snapshots(self)

    def diff(self, a: str | None, b: str) -> dict:
        from robotdata_sdk.snapshots import diff, load

        return diff(load(self, a) if a else None, load(self, b))

    def revert(self, snapshot_id: str, reason: str, **kw):
        from robotdata_sdk.snapshots import revert

        return revert(self, snapshot_id, reason, **kw)

    # -- training (spec §14) -------------------------------------------------
    def training_run(self, run_id: str, mode: str = "fixed", *, seed: int = 0,
                     snapshot: str | None = None, resume: bool = False, **kw):
        from robotdata_sdk.training import TrainingRun

        return TrainingRun(self, run_id, mode=mode, seed=seed, snapshot_id=snapshot,
                           resume=resume, **kw)

    def __len__(self) -> int:
        return len(self.layout.episode_ids())

    def __iter__(self) -> Iterator[Episode]:
        return iter(self.episodes())

    def episodes(self, **filters: Any) -> list[Episode]:
        """All episodes, optionally filtered by metadata, e.g. episodes(task="pick")."""
        out = []
        for ep_id in self.layout.episode_ids():
            ep = Episode(self, ep_id)
            if all(ep.meta.get(k) == v for k, v in filters.items()):
                out.append(ep)
        return sorted(out, key=_order)

    def episode(self, episode_id: str) -> Episode:
        if not self.layout.episode_file(episode_id).exists():
            raise KeyError(episode_id)
        return Episode(self, episode_id)

    def schema_for(self, source_id: str, schema_hash: str | None = None) -> SourceSchema | None:
        """The source's current schema, or the one with ``schema_hash`` (sources keep the
        schemas of their older attempts)."""
        p = self.layout.schema_file(source_id)
        if schema_hash is None:
            return SourceSchema.load(p) if p.exists() else None
        for cand in (p, p.with_name(f"schema-{schema_hash[:12]}.json")):
            if cand.exists():
                s = SourceSchema.load(cand)
                if s.schema_hash == schema_hash:
                    return s
        return None

    # -- verification ------------------------------------------------------
    def _media_hash(self, path: Path) -> str:
        """Many episodes share one video file: read it once while it does not change."""
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
        cache = self.__dict__.setdefault("_media_hashes", {})
        if key not in cache:
            cache[key] = sha256_file(path)
        return cache[key]

    def check_episode(self, episode_id: str) -> EpisodeCheck:
        meta = read_json(self.layout.episode_file(episode_id))
        manifest, err = read_manifest(self.layout, episode_id)
        if meta.get("status") == "recording" and manifest is None:
            return EpisodeCheck(episode_id, "recording",
                                issues=[Issue("NOT_CLOSED", "episode is still recording or the "
                                              "recorder was cut off; reopen Recorder to recover")])
        if manifest is None:
            return EpisodeCheck(episode_id, "incomplete",
                                issues=[Issue("MISSING_PART", "no final manifest; only durable "
                                              "parts are readable")])
        chk = EpisodeCheck(episode_id, "ready", seq_count=manifest["steps"]["seq_count"],
                           dropped=manifest["steps"]["dropped"])
        if err:
            chk.issues.append(Issue(err, "manifest checksum does not match",
                                    self.layout.rel(self.layout.manifest_file(episode_id))))
        covered = 0
        frames: dict[str, int] = {}
        for p in manifest["parts"]:
            path = self.root / p["path"]
            if not path.exists():
                chk.issues.append(Issue("MISSING_PART", "part file is missing", p["path"]))
                continue
            if path.stat().st_size != p["bytes"] or sha256_file(path) != p["sha256"]:
                chk.issues.append(Issue("HASH_MISMATCH", "part content changed", p["path"]))
                continue
            if is_video_stream(p["stream_id"]):
                with open(path, "rb") as f:
                    if f.read(8)[4:] != b"ftyp":
                        chk.issues.append(Issue("DECODE_FAILED", "not an MP4 file", p["path"]))
                frames[p["stream_id"]] = frames.get(p["stream_id"], 0) + p["rows"]
                continue
            try:
                n = pq.ParquetFile(path).metadata.num_rows
            except Exception as e:
                chk.issues.append(Issue("DECODE_FAILED", str(e), p["path"]))
                continue
            if n != p["rows"]:
                chk.issues.append(Issue("DECODE_FAILED", f"{n} rows, manifest says {p['rows']}",
                                        p["path"]))
            if p["stream_id"] == STEPS_STREAM:
                covered += p["rows"]
            else:
                key = p["stream_id"].removesuffix(".idx")
                frames[key] = frames.get(key, 0) - p["rows"]
        chk.rows = covered
        told = {f"cam.{c['name']}" for c in manifest.get("cameras", [])}
        if not chk.issues and (any(frames.values()) or set(frames) - told):
            chk.issues.append(Issue("MISSING_PART", "camera video and its frame index differ"))
        for st in manifest.get("streams", []):
            src = Path(st["uri"])
            if not src.is_absolute():
                src = self.root / src
            if not src.exists():
                chk.issues.append(Issue("MISSING_PART", f"{st['kind']} {st['stream_id']} is "
                                        "missing", str(src)))
            elif src.stat().st_size != st["bytes"] or self._media_hash(src) != st["sha256"]:
                chk.issues.append(Issue("HASH_MISMATCH", f"{st['kind']} {st['stream_id']} "
                                        "changed since import", str(src)))
        if not chk.issues and covered + chk.dropped != chk.seq_count:
            chk.issues.append(Issue("MISSING_PART",
                                    f"{chk.seq_count} seq issued, {covered} stored, "
                                    f"{chk.dropped} dropped"))
        schema = self.schema_for(meta["source_id"])
        if schema is None or schema.schema_hash != meta["schema_hash"]:
            alt = self.layout.schema_file(meta["source_id"]).with_name(
                f"schema-{meta['schema_hash'][:12]}.json")
            if not alt.exists():
                chk.issues.append(Issue("SCHEMA_MISMATCH", "schema for this episode not found"))
        if chk.issues:
            chk.status = "quarantined"
        return chk

    def verify(self) -> list[EpisodeCheck]:
        return [self.check_episode(e) for e in self.layout.episode_ids()]
