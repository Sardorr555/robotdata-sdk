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
    new_id,
    read_json,
    sha256_file,
    utc_now_iso,
)
from robotdata_sdk._version import __version__
from robotdata_sdk.adapters.common import (
    ImportIssue,
    ImportReport,
    adopt_schema,
    base_meta,
    coerce_or_issue,
    content_hash,
    episode_id_for,
    remember_field_map,
    resolve_field_map,
    revision_hash,
    save_import_record,
    write_imported_episode,
)
from robotdata_sdk.schema import FieldSpec, SchemaError, SourceSchema
from robotdata_sdk.storage import Journal, Layout, save_schema

DEFAULT_FEATURES = ("timestamp", "frame_index", "episode_index", "index", "task_index")
SUPPORTED_VERSIONS = ("v3.0",)
NUMERIC = {"float16", "float32", "float64", "int8", "int16", "int32", "int64",
           "uint8", "uint16", "uint32", "uint64", "bool"}


class LeRobotFormatError(ValueError):
    """The folder is not a readable LeRobot v3 dataset."""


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


# --------------------------------------------------------------------------- import


def _table_arrays(rows: pa.Table, columns: list[str]) -> dict[str, np.ndarray]:
    out = {}
    for c in columns:
        arr = rows[c].combine_chunks()
        if pa.types.is_fixed_size_list(arr.type) or pa.types.is_list(arr.type):
            arr = arr.flatten()
        out[c] = arr.to_numpy(zero_copy_only=False)
    return out


def import_lerobot(src: str | Path, archive: str | Path, *, source_id: str | None = None,
                   field_map: dict[str, str] | None = None, mode: str = "demonstration",
                   action_source: str = "unknown", split: str = "train",
                   dataset_id: str = "default",
                   schema: SourceSchema | None = None) -> ImportReport:
    """Import a LeRobot v3 folder into a local archive. Re-running it is idempotent."""
    source = LeRobotSource(src)
    layout = Layout(archive)
    layout.init()
    source_id = source_id or "lerobot-" + re.sub(r"[^A-Za-z0-9_.-]+", "-", source.root.name)
    signature = {k: f for k, f in source.features.items() if k not in DEFAULT_FEATURES}
    fmap = resolve_field_map(layout, source_id, signature,
                             default_field_map(source.features), field_map)
    found = schema_from_lerobot(source_id, source.features, fmap)
    given = schema if schema and schema.schema_hash != found.schema_hash else None
    schema = adopt_schema(found, schema)
    save_schema(layout, source_id, schema)
    remember_field_map(layout, source_id, signature, fmap)
    rev = revision_hash(fmap, action_source=action_source,
                        **({"schema": given.schema_hash} if given else {}))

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
            _import_episode(source, layout, journal, schema, fmap, rev, ep, report,
                            video_hash_cache, source_id=source_id, mode=mode,
                            action_source=action_source, split=split, dataset_id=dataset_id)
    finally:
        journal.close()
    save_import_record(
        layout, report, format="lerobot", codebase_version=source.info.get("codebase_version"),
        fps=source.fps, robot_type=source.info.get("robot_type"),
        info_sha256=sha256_file(source.root / "meta" / "info.json"),
        field_map=fmap, field_map_hash=rev, features=source.features)
    return report


def _import_episode(source: LeRobotSource, layout: Layout, journal: Journal,
                    schema: SourceSchema, fmap: dict[str, str], rev: str,
                    ep: dict[str, Any], report: ImportReport,
                    video_cache: dict[Path, tuple[str, int]], **opts: Any) -> None:
    idx = int(ep["episode_index"])

    def fail(kind: str, code: str, msg: str, **kw: Any) -> None:
        report.fail(kind, code, msg, idx, **kw)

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
        row, err, bad_field = coerce_or_issue(schema, step, i)
        if row is None:
            return fail("rejected", "BAD_VALUE", err, path=rel_data, field=bad_field,
                        expected="finite values of the declared shape",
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
    origin_id = "lerobot:" + content_hash(
        _table_arrays(rows, hashed_cols + ["timestamp"]),
        {"source_id": opts["source_id"],
         "videos": [(s["stream_id"], s["sha256"], s["from_s"], s["to_s"]) for s in streams]})
    episode_id = episode_id_for(origin_id, rev)
    report.episode_map[idx] = episode_id
    if layout.episode_file(episode_id).exists():
        report.duplicate.append(episode_id)
        return

    tasks = list(ep.get("tasks") or [])
    if not tasks and "task_index" in rows.column_names:
        tasks = [source.tasks.get(int(rows["task_index"][0].as_py()), "")]
    meta = base_meta(
        episode_id=episode_id, origin_id=origin_id, rev=rev, schema=schema,
        source_id=opts["source_id"], dataset_id=opts["dataset_id"],
        task=tasks[0] if tasks else "", mode=opts["mode"], split=opts["split"],
        outcome=outcome, extra={"tasks": tasks}, clock_id="lerobot-timestamp",
        import_info={"import_id": report.import_id, "format": "lerobot", "episode_index": idx,
                     "data_file": rel_data, "fps": source.fps,
                     "robot_type": source.info.get("robot_type")})
    write_imported_episode(layout, journal, schema, meta, out_rows, streams)
    report.ready.append(episode_id)


# --------------------------------------------------------------------------- export


class ExportError(RuntimeError):
    """Export would lose required data, or the written dataset does not read back equal."""

    def __init__(self, message: str, code: str = "EXPORT_FAILED",
                 episodes: list[str] | None = None):
        super().__init__(message)
        self.code = code
        self.episodes = episodes or []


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
                   episode_ids: Iterable[str] | None = None, snapshot: str | None = None,
                   fps: float | None = None, robot_type: str | None = None,
                   overwrite: bool = False, max_frame_age_ms: float | None = None
                   ) -> ExportReport:
    """Write a new LeRobot v3 folder from archive episodes, then read it back and compare.

    The source archive is never modified. A final observation-only row (no action, as the
    Gymnasium wrapper writes it) cannot be represented in LeRobot and is left out and
    counted; any other row without an action makes the episode incompatible.

    Cameras imported from LeRobot are copied as they are. Recorded cameras and raw HDF5 frames
    are encoded (H.264): every step gets the last frame that is not later than it. An episode
    where that frame is older than ``max_frame_age_ms`` (50 ms or one and a half frame periods)
    somewhere is skipped, never filled up with a guess.
    """
    from robotdata_sdk.dataset import Dataset

    ds = Dataset.open(archive)
    out = Path(out)
    if out.exists():
        if not overwrite:
            raise ExportError(f"{out} already exists")
        shutil.rmtree(out)
    report = ExportReport(out=str(out))
    if snapshot is not None:
        snap = ds.snapshot(snapshot)
        partial = [r for r in snap.rows_for("train")
                   if (r["from_ns"], r["to_ns"]) != (0, _episode_end(ds, r["episode_id"]))]
        if partial:
            raise ExportError("LeRobot v3 holds whole episodes only; the snapshot has partial "
                              "ranges", "RANGE_UNSUPPORTED", [r["episode_id"] for r in partial])
        wanted = [r["episode_id"] for r in snap.rows_for("train")]
    else:
        wanted = list(episode_ids) if episode_ids is not None else [e.episode_id
                                                                    for e in ds.episodes()]
    chosen = []
    for ep_id in wanted:
        ep = ds.episode(ep_id)
        adm = ep.meta.get("admission") or {}
        if adm.get("status") == "excluded":
            report.skipped.append({"episode_id": ep_id, "reason": adm.get("reason", "EXCLUDED")})
            continue
        chk = ds.check_episode(ep_id)
        if chk.status != "ready":
            report.skipped.append({"episode_id": ep_id, "reason": chk.status.upper(),
                                   "issues": [i.to_dict() for i in chk.issues]})
            continue
        chosen.append(ep)
    if not chosen:
        raise ExportError("no exportable episodes")
    # LeRobot has no per-frame target mask: exporting a partial correction would silently turn
    # the policy's context into a demonstration (spec §14).
    from robotdata_sdk.quality import AUTONOMOUS_MODES, intervention_rows

    masked = [e.episode_id for e in chosen if e.meta.get("mode") in AUTONOMOUS_MODES
              and intervention_rows(e.read(columns=["intervention", "action_source"]),
                                    e.meta).any()]
    if masked:
        raise ExportError(f"{len(masked)} episode(s) contain operator corrections whose action "
                          "mask LeRobot v3 cannot hold; export them to a mask-aware trainer "
                          "or select other episodes", "MASK_UNSUPPORTED", masked)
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

    encode = any(s["kind"] != "video" for e, _ in tables
                 for s in e.manifest.get("streams", [])) or \
        any(e.manifest.get("cameras") for e, _ in tables)
    views = {e.episode_id: {_camera_key(k): v for k, v in e.cameras.items()}
             for e, _ in tables} if encode else {}
    cams = {e.episode_id: sorted(views[e.episode_id]) if encode else
            sorted(s["stream_id"] for s in e.manifest.get("streams", [])) for e, _ in tables}
    video_keys = cams[tables[0][0].episode_id]
    for ep_id, have in cams.items():
        if have != video_keys:
            raise ExportError(f"episode {ep_id} has cameras {have}, others "
                              f"{video_keys}; export episodes with the same cameras")
    if encode:
        for key in video_keys:
            sizes = {(v[key].height, v[key].width) for v in views.values()}
            if len(sizes) > 1:
                raise ExportError(f"camera {key} has pictures of different sizes: "
                                  f"{sorted(sizes)}")
            h, w = sizes.pop()
            features[key] = {
                "dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                "info": {"video.height": h, "video.width": w, "video.codec": "h264",
                         "video.pix_fmt": "yuv420p", "video.is_depth_map": False,
                         "video.fps": fps, "video.channels": 3, "has_audio": False}}
    for key in video_keys if not encode else ():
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
        if encode:
            late = {k: _late(v, d["t_ns"][:keep], max_frame_age_ms)
                    for k, v in views[ep.episode_id].items()}
            if any(late.values()):
                report.skipped.append({"episode_id": ep.episode_id, "reason": "FRAMES_LOST",
                                       "steps_without_a_recent_frame": late})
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
        for key in video_keys if encode else ():
            row[f"videos/{key}/chunk_index"] = row[f"videos/{key}/file_index"] = 0
            row[f"videos/{key}/from_timestamp"] = global_index / fps
            row[f"videos/{key}/to_timestamp"] = (global_index + keep) / fps
        for s in ep.manifest.get("streams", []) if not encode else ():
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
    if encode:
        _encode_cameras(out, video_keys, views, tables, report, fps)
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

    _verify_export(out, tables, report, obs_names, schema, video_keys if not encode else [])
    return report


def _camera_key(name: str) -> str:
    return name if name.startswith("observation.") else f"observation.images.{name}"


def _late(view: Any, t_ns: list[int], max_age_ms: float | None) -> int:
    """Steps whose last frame is missing or too old."""
    age = max_age_ms if max_age_ms is not None else max(50.0, 1500.0 / (view.fps or 30))
    return sum(i is None for i in view.pick(t_ns, "last", round(age * 1e6)))


def _encode_cameras(out: Path, keys: list[str], views: dict[str, Any], tables: list[Any],
                    report: ExportReport, fps: float) -> None:
    """One file per camera; frame k of an episode sits at from_timestamp + its step's time."""
    from robotdata_sdk.video import Mp4Writer, need_av

    steps = {e.episode_id: tb["t_ns"].to_pylist() for e, tb in tables}
    for key in keys:
        path = out / "videos" / key / "chunk-000" / "file-000.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        w = None
        start = written = 0
        for x in report.episodes:
            view, ts = views[x["episode_id"]][key], steps[x["episode_id"]][:x["frames"]]
            for a in range(0, len(ts), 64):
                for t, f in zip(ts[a:a + 64], view.frames(ts[a:a + 64], "last"), strict=True):
                    if f.image is None:
                        raise ExportError(f"{x['episode_id']}: a frame of {key} cannot be read")
                    if w is None:
                        w = Mp4Writer(path, f.image.shape[1], f.image.shape[0], fps, crf=18)
                    w.add(f.image, round(start / fps * 1e6 + t / 1e3))
                    written += 1
            start += x["frames"]
        w.close()
        with need_av().open(str(path)) as c:  # read back: nothing was lost in the encoder
            got = sum(p.pts is not None for p in c.demux(c.streams.video[0]))
        if got != written:
            raise ExportError(f"camera {key}: {written} frames written, {got} read back")


def _episode_end(ds: Any, episode_id: str) -> int:
    t = ds.episode(episode_id).read(columns=["t_ns"])["t_ns"].to_pylist()
    return t[-1] + 1 if t else 0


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
