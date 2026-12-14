"""LeRobotDataset v3.0: scan, import into a local archive, export back (spec §10).

Reading uses only pyarrow and JSON: nothing from the imported folder is executed, and every
path built from ``info.json`` templates must stay inside the dataset folder.

Import
    Tabular frames are converted into the archive's own Parquet parts (one episode each).
    Videos stay where they are and are referenced in the episode manifest with size,
    SHA-256 and the episode's [from, to) time range, so a changed source file is detected.

Default field map (can be overridden, and is saved per source after the first import)
    action               -> action_sent
    next.reward          -> reward
    next.done            -> terminated   (LeRobot does not tell truncation from termination)
    next.success         -> episode outcome
    observation.<x>      -> observation.<x>
    other numeric        -> observation.<name>     (kept, flagged "extra" in the report)
    dtype video          -> referenced video stream
    image / string / ... -> unsupported: import stops unless the map says "ignore"
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from robotdata_sdk._util import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    new_id,
    read_json,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from robotdata_sdk._version import __version__
from robotdata_sdk.schema import FieldSpec, SchemaError, SourceSchema
from robotdata_sdk.storage import Journal, Layout, PartWriter, save_schema, write_manifest

DEFAULT_FEATURES = ("timestamp", "frame_index", "episode_index", "index", "task_index")
SUPPORTED_VERSIONS = ("v3.0",)
NUMERIC = {"float16", "float32", "float64", "int8", "int16", "int32", "int64",
           "uint8", "uint16", "uint32", "uint64", "bool"}
_ID_NAMESPACE = uuid.UUID("6f1c7b0e-2d4a-4d8e-9a51-6a2f6b0c9e11")


class LeRobotFormatError(ValueError):
    """The folder is not a readable LeRobot v3 dataset."""


@dataclass
class ImportIssue:
    code: str
    message: str
    episode_index: int | None = None
    path: str | None = None
    field: str | None = None
    expected: str | None = None
    fix: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None}


@dataclass
class ImportReport:
    import_id: str
    source_id: str
    source_path: str
    ready: list[str] = field(default_factory=list)
    duplicate: list[str] = field(default_factory=list)
    incomplete: list[int] = field(default_factory=list)
    rejected: list[int] = field(default_factory=list)
    issues: list[ImportIssue] = field(default_factory=list)
    warnings: list[ImportIssue] = field(default_factory=list)
    episode_map: dict[int, str] = field(default_factory=dict)

    @property
    def counts(self) -> dict[str, int]:
        return {"ready": len(self.ready), "duplicate": len(self.duplicate),
                "incomplete": len(self.incomplete), "rejected": len(self.rejected)}

    def to_dict(self) -> dict[str, Any]:
        return {
            "import_id": self.import_id, "source_id": self.source_id,
            "source_path": self.source_path, "counts": self.counts,
            "ready": self.ready, "duplicate": self.duplicate,
            "incomplete": self.incomplete, "rejected": self.rejected,
            "issues": [i.to_dict() for i in self.issues],
            "warnings": [i.to_dict() for i in self.warnings],
            "episode_map": {str(k): v for k, v in sorted(self.episode_map.items())},
        }


# --------------------------------------------------------------------------- reading


class LeRobotSource:
    """Read-only view of a LeRobot v3 folder."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        info_path = self.root / "meta" / "info.json"
        if not info_path.exists():
            raise LeRobotFormatError(f"{self.root}: no meta/info.json, not a LeRobot dataset")
        self.info: dict[str, Any] = read_json(info_path)
        version = self.info.get("codebase_version")
        if version not in SUPPORTED_VERSIONS:
            raise LeRobotFormatError(
                f"codebase_version {version!r} is not supported (need {SUPPORTED_VERSIONS}); "
                "convert older datasets with LeRobot's v2.1 -> v3.0 script first")
        for key in ("fps", "features", "data_path"):
            if key not in self.info:
                raise LeRobotFormatError(f"meta/info.json has no {key!r}")
        self.fps = float(self.info["fps"])
        self.features: dict[str, dict[str, Any]] = self.info["features"]
        self._episodes: list[dict[str, Any]] | None = None
        self._tasks: dict[int, str] | None = None
        self._tables: dict[Path, pa.Table] = {}

    # -- paths ---------------------------------------------------------------
    def _safe(self, rel: str) -> Path:
        p = (self.root / rel).resolve()
        if not p.is_relative_to(self.root):
            raise LeRobotFormatError(f"path {rel!r} points outside the dataset folder")
        return p

    def data_file(self, chunk: int, file: int) -> Path:
        return self._safe(self.info["data_path"].format(chunk_index=chunk, file_index=file))

    def video_file(self, key: str, chunk: int, file: int) -> Path:
        tpl = self.info.get("video_path")
        if not tpl:
            raise LeRobotFormatError("dataset has video features but no video_path")
        return self._safe(tpl.format(video_key=key, chunk_index=chunk, file_index=file))

    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    # -- metadata -----------------------------------------------------------
    @property
    def video_keys(self) -> list[str]:
        return sorted(k for k, f in self.features.items() if f.get("dtype") == "video")

    @property
    def episodes(self) -> list[dict[str, Any]]:
        if self._episodes is None:
            files = sorted((self.root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
            if not files:
                raise LeRobotFormatError("no meta/episodes/chunk-*/file-*.parquet")
            rows: list[dict[str, Any]] = []
            for f in files:
                t = pq.read_table(f)
                t = t.select([c for c in t.column_names if not c.startswith("stats/")])
                rows.extend(t.to_pylist())
            self._episodes = sorted(rows, key=lambda r: r["episode_index"])
        return self._episodes

    @property
    def tasks(self) -> dict[int, str]:
        if self._tasks is None:
            p = self.root / "meta" / "tasks.parquet"
            self._tasks = {}
            if p.exists():
                t = pq.read_table(p).to_pydict()
                self._tasks = {int(i): str(n) for i, n in zip(t["task_index"], t["task"],
                                                                strict=True)}
        return self._tasks

    def table(self, path: Path) -> pa.Table:
        if path not in self._tables:
            self._tables[path] = pq.read_table(path)
        return self._tables[path]

    def episode_rows(self, ep: dict[str, Any]) -> pa.Table:
        """Rows of one episode from its (shared) data file, ordered by frame_index."""
        path = self.data_file(ep["data/chunk_index"], ep["data/file_index"])
        t = self.table(path)
        rows = t.filter(pc.equal(t["episode_index"], ep["episode_index"]))
        if rows.num_rows and "frame_index" in rows.column_names:
            rows = rows.sort_by("frame_index")
        return rows

    def describe(self, preview_steps: int = 5) -> dict[str, Any]:
        eps = self.episodes
        fmap = default_field_map(self.features)
        first = None
        if eps:
            try:
                rows = self.episode_rows(eps[0]).slice(0, preview_steps)
                first = {c: _jsonable(rows[c].to_pylist()) for c in rows.column_names}
            except (OSError, LeRobotFormatError) as e:
                first = {"error": str(e)}
        return {
            "format": "lerobot", "codebase_version": self.info.get("codebase_version"),
            "root": str(self.root), "fps": self.fps, "robot_type": self.info.get("robot_type"),
            "total_episodes": self.info.get("total_episodes"), "episodes_found": len(eps),
            "total_frames": self.info.get("total_frames"), "tasks": self.tasks,
            "cameras": self.video_keys,
            "features": {k: {"dtype": f.get("dtype"), "shape": f.get("shape"),
                             "maps_to": fmap.get(k, "default")}
                         for k, f in self.features.items()},
            "preview": first,
        }


def _jsonable(v: Any) -> Any:
    if isinstance(v, float) and not np.isfinite(v):
        return str(v)
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return v


def is_lerobot_dir(path: str | Path) -> bool:
    return (Path(path) / "meta" / "info.json").exists()


# --------------------------------------------------------------------------- field map


def default_field_map(features: dict[str, dict[str, Any]]) -> dict[str, str]:
    """feature name -> target. Targets: action, reward, done, success, video,
    observation:<key>, ignore, unsupported."""
    out: dict[str, str] = {}
    for name, f in features.items():
        if name in DEFAULT_FEATURES:
            continue
        dtype = f.get("dtype")
        if dtype == "video":
            out[name] = "video"
        elif dtype not in NUMERIC:
            out[name] = "unsupported"
        elif name == "action":
            out[name] = "action"
        elif name == "next.reward":
            out[name] = "reward"
        elif name == "next.done":
            out[name] = "done"
        elif name == "next.success":
            out[name] = "success"
        elif name.startswith("observation."):
            out[name] = "observation:" + name[len("observation."):]
        else:
            out[name] = "observation:" + name
    return out


def _spec_for(feature: dict[str, Any]) -> FieldSpec:
    shape = tuple(int(d) for d in feature.get("shape", []))
    names = feature.get("names")
    if isinstance(names, dict):  # older LeRobot: {"motors": [...]}
        names = next(iter(names.values()), None)
    if names is not None and (len(shape) != 1 or len(names) != shape[0]):
        names = None
    return FieldSpec(dtype=feature["dtype"], shape=shape, unit="unknown",
                     names=tuple(names) if names else None)


def schema_from_lerobot(name: str, features: dict[str, dict[str, Any]],
                        fmap: dict[str, str]) -> SourceSchema:
    obs: dict[str, FieldSpec] = {}
    action: FieldSpec | None = None
    for feat, target in fmap.items():
        if target == "action":
            action = _spec_for(features[feat])
        elif target.startswith("observation:"):
            obs[target.split(":", 1)[1]] = _spec_for(features[feat])
    if action is None:
        raise SchemaError("field map has no action; map one feature to 'action'")
    if not obs:
        raise SchemaError("field map has no observation fields")
    return SourceSchema(name=name, observation=obs, action=action)


def _features_hash(features: dict[str, dict[str, Any]]) -> str:
    slim = {k: {"dtype": f.get("dtype"), "shape": list(f.get("shape", []))}
            for k, f in features.items()}
    return sha256_bytes(canonical_json(slim))


# --------------------------------------------------------------------------- import


def _content_hash(rows: pa.Table, columns: list[str], extra: dict[str, Any]) -> str:
    """Deterministic hash of an attempt's content (independent of path and import time)."""
    h = []
    for c in sorted(columns):
        arr = rows[c].combine_chunks()
        flat = arr.flatten() if pa.types.is_fixed_size_list(arr.type) or \
            pa.types.is_list(arr.type) else arr
        np_arr = flat.to_numpy(zero_copy_only=False)
        h.append(c + ":" + sha256_bytes(np.ascontiguousarray(np_arr).tobytes()))
    h.append(canonical_json(extra).decode())
    return sha256_bytes("\n".join(h).encode())


def import_lerobot(src: str | Path, archive: str | Path, *, source_id: str | None = None,
                   field_map: dict[str, str] | None = None, mode: str = "demonstration",
                   action_source: str = "unknown", split: str = "train",
                   dataset_id: str = "default") -> ImportReport:
    """Import a LeRobot v3 folder into a local archive. Re-running it is idempotent."""
    source = LeRobotSource(src)
    layout = Layout(archive)
    layout.init()
    source_id = source_id or "lerobot-" + re.sub(r"[^A-Za-z0-9_.-]+", "-", source.root.name)
    fmap = _resolve_field_map(layout, source_id, source.features, field_map)
    unsupported = sorted(k for k, t in fmap.items() if t == "unsupported")
    if unsupported:
        raise SchemaError(
            f"features with no supported mapping: {unsupported}. Map them to 'ignore' "
            "explicitly to import without them (their data will not be imported)")
    schema = schema_from_lerobot(source_id, source.features, fmap)
    save_schema(layout, source_id, schema)
    # what the values mean is part of the revision: same map + same meaning -> same record
    map_hash = sha256_bytes(canonical_json({"field_map": fmap, "action_source": action_source}))

    report = ImportReport(import_id=new_id(), source_id=source_id, source_path=str(source.root))
    journal = Journal(layout.journal)
    video_hash_cache: dict[Path, tuple[str, int]] = {}
    try:
        meta_eps = source.episodes
        if source.info.get("total_episodes") not in (None, len(meta_eps)):
            report.warnings.append(ImportIssue(
                "COUNT_MISMATCH", f"info.json says {source.info.get('total_episodes')} "
                f"episodes, meta/episodes lists {len(meta_eps)}", path="meta/info.json"))
        for ep in meta_eps:
            _import_episode(source, layout, journal, schema, fmap, map_hash, ep, report,
                            video_hash_cache, source_id=source_id, mode=mode,
                            action_source=action_source, split=split, dataset_id=dataset_id)
    finally:
        journal.close()
    record = {
        **report.to_dict(), "format": "lerobot",
        "codebase_version": source.info.get("codebase_version"),
        "fps": source.fps, "robot_type": source.info.get("robot_type"),
        "info_sha256": sha256_file(source.root / "meta" / "info.json"),
        "field_map": fmap, "field_map_hash": map_hash,
        "features": source.features, "imported_at_utc": utc_now_iso(),
        "sdk_version": __version__,
    }
    atomic_write_json(layout.root / "imports" / f"{report.import_id}.json", record)
    return report


def _resolve_field_map(layout: Layout, source_id: str, features: dict[str, Any],
                       given: dict[str, str] | None) -> dict[str, str]:
    """Explicit map > saved map for this source (same features) > default map."""
    saved_path = layout.root / "sources" / source_id / "fieldmap.json"
    fhash = _features_hash(features)
    if given is not None:
        fmap = {**default_field_map(features), **given}
    elif saved_path.exists():
        saved = read_json(saved_path)
        if saved["features_hash"] != fhash:
            raise SchemaError(
                f"source {source_id!r} was imported with different features before; "
                "pass an explicit field map (or another source id) to confirm the new mapping")
        fmap = saved["field_map"]
    else:
        fmap = default_field_map(features)
    unknown = set(fmap) - set(features)
    if unknown:
        raise SchemaError(f"field map names features that are not in the dataset: "
                          f"{sorted(unknown)}")
    atomic_write_json(saved_path, {"features_hash": fhash, "field_map": fmap,
                                   "saved_at_utc": utc_now_iso()})
    return fmap


def _import_episode(source: LeRobotSource, layout: Layout, journal: Journal,
                    schema: SourceSchema, fmap: dict[str, str], map_hash: str,
                    ep: dict[str, Any], report: ImportReport,
                    video_cache: dict[Path, tuple[str, int]], **opts: Any) -> None:
    idx = int(ep["episode_index"])

    def fail(kind: str, code: str, msg: str, **kw: Any) -> None:
        report.issues.append(ImportIssue(code, msg, episode_index=idx, **kw))
        (report.incomplete if kind == "incomplete" else report.rejected).append(idx)

    # --- rows -------------------------------------------------------------
    try:
        data_path = source.data_file(ep["data/chunk_index"], ep["data/file_index"])
    except LeRobotFormatError as e:
        return fail("rejected", "BAD_PATH", str(e))
    rel_data = source.rel(data_path)
    if not data_path.exists():
        return fail("incomplete", "MISSING_PART", "data file is missing", path=rel_data,
                    fix="restore the file or re-export the dataset")
    try:
        rows = source.episode_rows(ep)
    except (OSError, pa.ArrowException) as e:
        return fail("rejected", "DECODE_FAILED", f"cannot read data file: {e}", path=rel_data)
    n = rows.num_rows
    length = int(ep.get("length", n))
    if n != length:
        return fail("incomplete", "MISSING_PART",
                    f"{n} rows in data file, metadata says length={length}", path=rel_data,
                    field="frame_index", expected=f"{length} rows",
                    fix="the data file was cut short; restore it from the original")
    for col in ("frame_index", "timestamp"):
        if col not in rows.column_names:
            return fail("rejected", "SCHEMA_MISMATCH", f"column {col!r} is missing",
                        path=rel_data, field=col)
    frame_index = rows["frame_index"].to_pylist()
    if frame_index != list(range(n)):
        return fail("incomplete", "MISSING_PART", "frame_index is not 0..length-1",
                    path=rel_data, field="frame_index", expected=f"0..{n - 1}",
                    fix="frames are missing or duplicated in the data file")
    ts = np.asarray(rows["timestamp"].to_pylist(), dtype=np.float64)
    if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) < 0):
        return fail("rejected", "BAD_TIMESTAMP", "timestamps are not finite and increasing",
                    path=rel_data, field="timestamp", expected="non-decreasing seconds")
    drift = np.abs(ts - np.arange(n) / source.fps).max() if n else 0.0
    if drift > 0.5 / source.fps:
        report.warnings.append(ImportIssue(
            "CLOCK_DRIFT", f"timestamps drift up to {drift * 1000:.1f} ms from fps grid",
            episode_index=idx, path=rel_data, field="timestamp"))

    # --- values -------------------------------------------------------------
    columns: dict[str, list[Any]] = {}
    for feat, target in fmap.items():
        if target in ("video", "ignore"):
            continue
        if feat not in rows.column_names:
            return fail("rejected", "SCHEMA_MISMATCH", f"column {feat!r} is missing",
                        path=rel_data, field=feat)
        columns[feat] = rows[feat].to_pylist()
    action_feat = next(f for f, t in fmap.items() if t == "action")
    obs_feats = {f: t.split(":", 1)[1] for f, t in fmap.items() if t.startswith("observation:")}
    reward_feat = next((f for f, t in fmap.items() if t == "reward"), None)
    done_feat = next((f for f, t in fmap.items() if t == "done"), None)
    success_feat = next((f for f, t in fmap.items() if t == "success"), None)

    def scalar(v: Any) -> Any:
        return v[0] if isinstance(v, list) and len(v) == 1 else v

    def shaped(feat: str, i: int, spec: FieldSpec) -> Any:
        v = columns[feat][i]  # LeRobot stores shape (1,) features as plain scalars
        return [v] if spec.shape == (1,) and v is not None and not isinstance(v, list) else v

    out_rows = []
    for i in range(n):
        step = {
            "observation": {k: shaped(f, i, schema.observation[k])
                            for f, k in obs_feats.items()},
            "action_sent": shaped(action_feat, i, schema.action),
            "action_source": opts["action_source"],
            "reward": None if reward_feat is None else scalar(columns[reward_feat][i]),
            "terminated": bool(scalar(columns[done_feat][i])) if done_feat else False,
            "is_last": i == n - 1,
        }
        if step["action_sent"] is None:
            return fail("rejected", "MISSING_ACTION", f"frame {i} has no action",
                        path=rel_data, field=action_feat)
        try:
            row = schema.coerce_step(step)
        except SchemaError as e:
            field_name = str(e).split(":", 1)[0]
            return fail("rejected", "BAD_VALUE", f"frame {i}: {e}", path=rel_data,
                        field=field_name, expected="finite values of the declared shape",
                        fix="fix or drop this episode in the source dataset")
        row["seq"] = i
        row["t_ns"] = int(round(float(ts[i]) * 1e9))
        out_rows.append(row)

    outcome = "unknown"
    if success_feat:
        succ = [bool(scalar(v)) for v in columns[success_feat]]
        outcome = "success" if any(succ) else "failure"
        if any(succ[:-1]):
            report.warnings.append(ImportIssue(
                "LOSSY_FIELD", f"{success_feat} is true before the last frame; only the "
                "episode outcome is kept", episode_index=idx, field=success_feat))

    # --- videos (referenced in place) ------------------------------------------
    streams = []
    for key in source.video_keys:
        if fmap.get(key) != "video":
            continue
        try:
            vpath = source.video_file(key, ep[f"videos/{key}/chunk_index"],
                                      ep[f"videos/{key}/file_index"])
        except KeyError:
            return fail("rejected", "SCHEMA_MISMATCH", f"no video location for {key}",
                        field=key)
        except LeRobotFormatError as e:
            return fail("rejected", "BAD_PATH", str(e), field=key)
        if not vpath.exists():
            return fail("incomplete", "MISSING_PART", "video file is missing",
                        path=source.rel(vpath), field=key)
        if vpath not in video_cache:
            video_cache[vpath] = (sha256_file(vpath), vpath.stat().st_size)
        digest, size = video_cache[vpath]
        finfo = source.features[key].get("info", {})
        streams.append({
            "stream_id": key, "kind": "video", "uri": vpath.as_posix(),
            "source_rel": source.rel(vpath), "sha256": digest, "bytes": size,
            "from_s": float(ep[f"videos/{key}/from_timestamp"]),
            "to_s": float(ep[f"videos/{key}/to_timestamp"]),
            "fps": finfo.get("video.fps", source.fps), "codec": finfo.get("video.codec"),
            "shape": list(source.features[key].get("shape", [])),
        })

    # --- identity, dedup ---------------------------------------------------------
    hashed_cols = [f for f, t in fmap.items() if t not in ("video", "ignore")]
    origin_id = "lerobot:" + _content_hash(
        rows, hashed_cols + ["timestamp"],
        {"source_id": opts["source_id"],
         "videos": [(s["stream_id"], s["sha256"], s["from_s"], s["to_s"]) for s in streams]})
    episode_id = str(uuid.uuid5(_ID_NAMESPACE, origin_id + ":" + map_hash))
    report.episode_map[idx] = episode_id
    if layout.episode_file(episode_id).exists():
        report.duplicate.append(episode_id)
        return

    tasks = list(ep.get("tasks") or [])
    if not tasks and "task_index" in rows.column_names:
        tasks = [source.tasks.get(int(rows["task_index"][0].as_py()), "")]
    meta = {
        "episode_id": episode_id, "project_id": "local", "dataset_id": opts["dataset_id"],
        "session_id": None, "source_id": opts["source_id"], "robot_id": None, "sim_id": None,
        "schema_hash": schema.schema_hash, "task": tasks[0] if tasks else "",
        "mode": opts["mode"], "split": opts["split"], "policy_id": None, "policy_hash": None,
        "origin_id": origin_id, "revision": map_hash[:12],
        "started_at_utc": None, "clock_id": "lerobot-timestamp",
        "sdk_version": __version__, "status": "ready", "end_reason": "imported",
        "outcome": outcome, "dropped_steps": 0, "ended_at_utc": None,
        "extra": {"tasks": tasks},
        "import": {"import_id": report.import_id, "format": "lerobot",
                   "episode_index": idx, "data_file": rel_data, "fps": source.fps,
                   "robot_type": source.info.get("robot_type")},
    }
    writer = PartWriter(layout, episode_id, schema)
    for r in out_rows:
        writer.add(r, 0.0)
    info = writer.write()
    if info is not None:
        journal.add_part(episode_id, info)
    write_manifest(layout, meta, writer.parts, seq_count=n, dropped=0, streams=streams)
    atomic_write_json(layout.episode_file(episode_id), meta)
    report.ready.append(episode_id)


# --------------------------------------------------------------------------- export


class ExportError(RuntimeError):
    """Export would lose required data, or the written dataset does not read back equal."""


@dataclass
class ExportReport:
    out: str
    episodes: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)
    dropped_final_observations: int = 0
    total_frames: int = 0

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def _hf_type(spec: FieldSpec) -> tuple[pa.DataType, list[int]]:
    base = pa.from_numpy_dtype(np.dtype(spec.dtype))
    if spec.shape in ((), (1,)):
        return base, [1]
    if len(spec.shape) == 1:
        return pa.list_(base, spec.shape[0]), [spec.shape[0]]
    raise ExportError(f"shape {spec.shape} is not supported by the LeRobot export yet")


def export_lerobot(archive: str | Path, out: str | Path, *,
                   episode_ids: Iterable[str] | None = None, fps: float | None = None,
                   robot_type: str | None = None, overwrite: bool = False) -> ExportReport:
    """Write a new LeRobot v3 folder from archive episodes, then read it back and compare.

    The source archive is never modified. A final observation-only row (no action, as the
    Gymnasium wrapper writes it) cannot be represented in LeRobot and is left out and
    counted; any other row without an action makes the episode incompatible.
    """
    from robotdata_sdk.dataset import Dataset

    ds = Dataset.open(archive)
    out = Path(out)
    if out.exists():
        if not overwrite:
            raise ExportError(f"{out} already exists")
        shutil.rmtree(out)
    report = ExportReport(out=str(out))
    wanted = list(episode_ids) if episode_ids is not None else [e.episode_id
                                                                for e in ds.episodes()]
    chosen = []
    for ep_id in wanted:
        ep = ds.episode(ep_id)
        chk = ds.check_episode(ep_id)
        if chk.status != "ready":
            report.skipped.append({"episode_id": ep_id, "reason": chk.status.upper(),
                                   "issues": [i.to_dict() for i in chk.issues]})
            continue
        chosen.append(ep)
    if not chosen:
        raise ExportError("no exportable episodes")
    hashes = {e.meta["schema_hash"] for e in chosen}
    if len(hashes) > 1:
        raise ExportError("episodes use different schemas; export one schema at a time "
                          f"({len(hashes)} found)")
    schema = ds.schema_for(chosen[0].meta["source_id"])
    if schema is None or schema.schema_hash not in hashes:
        raise ExportError("schema of the selected episodes is not available")
    if fps is None:
        fps = chosen[0].meta.get("import", {}).get("fps")
    if fps is None:
        raise ExportError("fps is required for episodes that were not imported from LeRobot")
    import_info = _import_record(ds, chosen[0])

    # --- features ---------------------------------------------------------------
    features: dict[str, dict[str, Any]] = {}
    arrow_fields: list[pa.Field] = []
    obs_names = {}
    for k in sorted(schema.observation):
        name = f"observation.{k}"
        obs_names[k] = name
        t, shape = _hf_type(schema.observation[k])
        features[name] = {"dtype": schema.observation[k].dtype, "shape": shape,
                          "names": list(schema.observation[k].names)
                          if schema.observation[k].names else None}
        arrow_fields.append(pa.field(name, t))
    t, shape = _hf_type(schema.action)
    features["action"] = {"dtype": schema.action.dtype, "shape": shape,
                          "names": list(schema.action.names) if schema.action.names else None}
    arrow_fields.append(pa.field("action", t))

    tables = []
    for ep in chosen:
        tables.append((ep, ep.read()))
    has_reward = any(tb["reward"].null_count < tb.num_rows for _, tb in tables)
    has_success = any(e.meta.get("outcome") in ("success", "failure") for e, _ in tables)
    if has_reward:
        features["next.reward"] = {"dtype": "float32", "shape": [1], "names": None}
        arrow_fields.append(pa.field("next.reward", pa.float32()))
    features["next.done"] = {"dtype": "bool", "shape": [1], "names": None}
    arrow_fields.append(pa.field("next.done", pa.bool_()))
    if has_success:
        features["next.success"] = {"dtype": "bool", "shape": [1], "names": None}
        arrow_fields.append(pa.field("next.success", pa.bool_()))

    video_keys = sorted({s["stream_id"] for e, _ in tables
                         for s in (e.manifest or {}).get("streams", []) if s["kind"] == "video"})
    for e, _ in tables:
        have = sorted(s["stream_id"] for s in e.manifest.get("streams", []))
        if have != video_keys:
            raise ExportError(f"episode {e.episode_id} has cameras {have}, others "
                              f"{video_keys}; export episodes with the same cameras")
    for key in video_keys:
        src_feat = (import_info or {}).get("features", {}).get(key)
        features[key] = src_feat or {"dtype": "video", "shape": None, "names": None}
    for name, dtype in (("timestamp", "float32"), ("frame_index", "int64"),
                        ("episode_index", "int64"), ("index", "int64"),
                        ("task_index", "int64")):
        features[name] = {"dtype": dtype, "shape": [1], "names": None}
    arrow_fields += [pa.field("timestamp", pa.float32()), pa.field("frame_index", pa.int64()),
                     pa.field("episode_index", pa.int64()), pa.field("index", pa.int64()),
                     pa.field("task_index", pa.int64())]
    data_schema = pa.schema(arrow_fields)

    # --- rows -------------------------------------------------------------------
    task_ids: dict[str, int] = {}
    cols: dict[str, list[Any]] = {f.name: [] for f in data_schema}
    ep_rows: list[dict[str, Any]] = []
    video_files: dict[tuple[str, str], int] = {}
    global_index = 0
    for ep, tb in tables:
        d = tb.to_pydict()
        n = len(d["seq"])
        keep = n
        if n and d["action_sent"][-1] is None and d["is_last"][-1]:
            keep = n - 1
            report.dropped_final_observations += 1
        if any(a is None for a in d["action_sent"][:keep]) or keep == 0:
            report.skipped.append({"episode_id": ep.episode_id, "reason": "MISSING_ACTION"})
            continue
        task = ep.meta.get("task") or ""
        tid = task_ids.setdefault(task, len(task_ids))
        exported_index = len(ep_rows)
        for i in range(keep):
            for k, name in obs_names.items():
                v = d[f"observation.{k}"][i]
                cols[name].append(v[0] if schema.observation[k].shape == (1,) else v)
            a = d["action_sent"][i]
            cols["action"].append(a[0] if schema.action.shape == (1,) else a)
            if has_reward:
                r = d["reward"][i]
                cols["next.reward"].append(0.0 if r is None else r)
            last = i == keep - 1
            cols["next.done"].append(True if last else bool(d["terminated"][i]
                                                             or d["truncated"][i]))
            if has_success:
                cols["next.success"].append(last and ep.meta.get("outcome") == "success")
            cols["timestamp"].append(d["t_ns"][i] / 1e9)
            cols["frame_index"].append(i)
            cols["episode_index"].append(exported_index)
            cols["index"].append(global_index + i)
            cols["task_index"].append(tid)
        row = {"episode_index": exported_index, "tasks": [task], "length": keep,
               "data/chunk_index": 0, "data/file_index": 0,
               "dataset_from_index": global_index, "dataset_to_index": global_index + keep}
        for s in ep.manifest.get("streams", []):
            fkey = (s["stream_id"], s["sha256"])
            if fkey not in video_files:
                video_files[fkey] = sum(1 for k in video_files if k[0] == s["stream_id"])
            row[f"videos/{s['stream_id']}/chunk_index"] = 0
            row[f"videos/{s['stream_id']}/file_index"] = video_files[fkey]
            row[f"videos/{s['stream_id']}/from_timestamp"] = s["from_s"]
            row[f"videos/{s['stream_id']}/to_timestamp"] = s["to_s"]
        row["meta/episodes/chunk_index"] = 0
        row["meta/episodes/file_index"] = 0
        ep_rows.append(row)
        report.episodes.append({"episode_index": exported_index, "episode_id": ep.episode_id,
                                "origin_id": ep.meta.get("origin_id"), "frames": keep,
                                "source_rows": n})
        global_index += keep
    if not ep_rows:
        raise ExportError("no compatible episodes after checking actions")
    report.total_frames = global_index

    # --- write ------------------------------------------------------------------
    (out / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (out / "data" / "chunk-000").mkdir(parents=True)
    data_table = pa.table({f.name: pa.array(cols[f.name], type=f.type) for f in data_schema},
                          schema=data_schema)
    pq.write_table(data_table, out / "data" / "chunk-000" / "file-000.parquet")
    pq.write_table(pa.Table.from_pylist(ep_rows),
                   out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    _write_tasks(out / "meta" / "tasks.parquet", task_ids)
    for (key, digest), file_idx in video_files.items():
        src = _find_stream(tables, key, digest)
        dst = out / "videos" / key / "chunk-000" / f"file-{file_idx:03d}.mp4"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src["uri"], dst)
        if sha256_file(dst) != digest:
            raise ExportError(f"video {src['uri']} changed while exporting")
    info = {
        "codebase_version": "v3.0", "fps": int(fps) if float(fps).is_integer() else fps,
        "features": features, "total_episodes": len(ep_rows), "total_frames": global_index,
        "total_tasks": len(task_ids), "chunks_size": 1000, "data_files_size_in_mb": 100,
        "video_files_size_in_mb": 200,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": ("videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
                       if video_keys else None),
        "robot_type": robot_type or (import_info or {}).get("robot_type"),
        "splits": {"train": f"0:{len(ep_rows)}"},
    }
    atomic_write_bytes(out / "meta" / "info.json", json.dumps(info, indent=4).encode())
    atomic_write_json(out / "meta" / "stats.json", _stats(data_table, features))
    atomic_write_json(out / "robotdata_export.json", {
        "exported_at_utc": utc_now_iso(), "sdk_version": __version__,
        "archive": str(Path(archive).resolve()), **report.to_dict()})

    _verify_export(out, tables, report, obs_names, schema, video_keys)
    return report


def _import_record(ds: Any, ep: Any) -> dict[str, Any] | None:
    imp = ep.meta.get("import") or {}
    p = ds.root / "imports" / f"{imp.get('import_id')}.json"
    return read_json(p) if imp and p.exists() else None


def _find_stream(tables: list[Any], key: str, digest: str) -> dict[str, Any]:
    for e, _ in tables:
        for s in e.manifest.get("streams", []):
            if s["stream_id"] == key and s["sha256"] == digest:
                return s
    raise KeyError(key)


def _write_tasks(path: Path, task_ids: dict[str, int]) -> None:
    """tasks.parquet indexed by task text, the way pandas (and LeRobot) read it back."""
    names = sorted(task_ids, key=task_ids.get)
    table = pa.table({"task_index": pa.array([task_ids[n] for n in names], pa.int64()),
                      "task": pa.array(names, pa.string())})
    pandas_meta = {
        "index_columns": ["task"],
        "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode",
                            "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}],
        "columns": [
            {"name": "task_index", "field_name": "task_index", "pandas_type": "int64",
             "numpy_type": "int64", "metadata": None},
            {"name": "task", "field_name": "task", "pandas_type": "unicode",
             "numpy_type": "object", "metadata": None},
        ],
        "attributes": {}, "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.2.3",
    }
    table = table.replace_schema_metadata({b"pandas": json.dumps(pandas_meta).encode()})
    pq.write_table(table, path)


def _stats(table: pa.Table, features: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, f in features.items():
        if f.get("dtype") in (None, "video") or name not in table.column_names:
            continue
        col = table[name].combine_chunks()
        if pa.types.is_fixed_size_list(col.type):
            arr = col.flatten().to_numpy(zero_copy_only=False).reshape(len(col), -1)
        else:
            arr = col.to_numpy(zero_copy_only=False).reshape(-1, 1)
        arr = arr.astype(np.float64)
        q = np.quantile(arr, [0.01, 0.10, 0.50, 0.90, 0.99], axis=0)
        out[name] = {
            "min": arr.min(0).tolist(), "max": arr.max(0).tolist(),
            "mean": arr.mean(0).tolist(), "std": arr.std(0).tolist(), "count": [len(arr)],
            "q01": q[0].tolist(), "q10": q[1].tolist(), "q50": q[2].tolist(),
            "q90": q[3].tolist(), "q99": q[4].tolist(),
        }
    return out


def _verify_export(out: Path, tables: list[Any], report: ExportReport,
                   obs_names: dict[str, str], schema: SourceSchema,
                   video_keys: list[str]) -> None:
    """Read the written folder back with the importer's reader and compare (spec §10)."""
    src = LeRobotSource(out)
    by_id = {e.episode_id: tb for e, tb in tables}
    manifests = {e.episode_id: e.manifest for e, _ in tables}
    if len(src.episodes) != len(report.episodes):
        raise ExportError("episode count differs after export")
    for meta_ep, exp in zip(src.episodes, report.episodes, strict=True):
        rows = src.episode_rows(meta_ep)
        orig = by_id[exp["episode_id"]].slice(0, exp["frames"]).to_pydict()
        if rows.num_rows != exp["frames"]:
            raise ExportError(f"{exp['episode_id']}: frame count differs after export")
        got_t = np.asarray(rows["timestamp"].to_pylist(), np.float32)
        want_t = (np.asarray(orig["t_ns"], np.float64) / 1e9).astype(np.float32)
        if not np.array_equal(got_t, want_t):
            raise ExportError(f"{exp['episode_id']}: timestamps differ after export")
        pairs = [("action", "action_sent", schema.action)] + [
            (name, f"observation.{k}", schema.observation[k]) for k, name in obs_names.items()]
        for col, ocol, spec in pairs:
            got = rows[col].to_pylist()
            if spec.shape == (1,):
                got = [[v] for v in got]
            want = orig[ocol]
            if not np.array_equal(np.asarray(got, dtype=spec.dtype),
                                  np.asarray(want, dtype=spec.dtype)):
                raise ExportError(f"{exp['episode_id']}: {col} differs after export")
        for key in video_keys:
            s = next(x for x in manifests[exp["episode_id"]]["streams"]
                     if x["stream_id"] == key)
            if (meta_ep[f"videos/{key}/from_timestamp"], meta_ep[f"videos/{key}/to_timestamp"]) \
                    != (s["from_s"], s["to_s"]):
                raise ExportError(f"{exp['episode_id']}: camera {key} range differs")
