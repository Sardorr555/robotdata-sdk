"""RLDS datasets stored as TFDS (spec §10).

The dataset is opened with ``tfds.builder_from_directory``: it reads ``dataset_info.json`` and
``features.json`` only, so no builder code from the imported folder is ever executed.

Step fields read: observation, action, reward, discount, is_first, is_last, is_terminal.
* The last step (``is_last``) carries only the final observation: RLDS leaves its action,
  reward and discount undefined, so no action is invented for it (``last_step_action="keep"``
  overrides this for datasets that do store a real one).
* ``is_terminal`` on the last step -> terminated; ``is_last`` without it -> truncated.
* Episodes flagged invalid are imported for viewing but excluded from training.
* RLDS has no time axis: a ``timestamp`` step field is used if present, else ``fps=`` must be
  given (time is never guessed).
* Images are not imported yet (they need the video pipeline); map them to "ignore".
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from robotdata_sdk._util import new_id, sha256_file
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
    schema_from_map,
    write_imported_episode,
)
from robotdata_sdk.schema import FieldSpec, SchemaError, SourceSchema
from robotdata_sdk.storage import Journal, Layout, save_schema

STRUCTURE = ("is_first", "is_last", "is_terminal")
META = "episode_metadata/"


class RLDSFormatError(ValueError):
    """The folder is not a readable TFDS / RLDS dataset."""


def _tfds():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    try:
        import tensorflow_datasets as tfds
    except ImportError as e:  # pragma: no cover
        raise ImportError("RLDS support needs: pip install 'robotdata-sdk[rlds]' "
                          "(tensorflow-datasets and tensorflow)") from e
    return tfds


def find_dataset_dir(src: str | Path) -> Path:
    """The version folder holding dataset_info.json (src itself or up to 3 levels below)."""
    src = Path(src).resolve()
    if (src / "dataset_info.json").exists():
        return src
    found = sorted(p.parent for p in src.glob("**/dataset_info.json")
                   if len(p.relative_to(src).parts) <= 4)
    if not found:
        raise RLDSFormatError(f"{src}: no dataset_info.json, not a TFDS dataset folder")
    if len(found) > 1:
        raise RLDSFormatError("several TFDS datasets found, pass one of: "
                              + ", ".join(str(p) for p in found))
    return found[0]


def is_rlds_dir(path: str | Path) -> bool:
    try:
        find_dataset_dir(path)
        return True
    except RLDSFormatError:
        return False


def _flatten_features(feat: Any, prefix: str = "") -> dict[str, dict[str, Any]]:
    """TFDS feature tree -> {"observation/state": {"dtype", "shape", "kind"}}."""
    tfds = _tfds()
    out: dict[str, dict[str, Any]] = {}
    if isinstance(feat, tfds.features.FeaturesDict):
        for k in sorted(feat.keys()):
            out.update(_flatten_features(feat[k], f"{prefix}{k}/"))
        return out
    name = prefix.rstrip("/")
    if isinstance(feat, tfds.features.Text):
        out[name] = {"dtype": "string", "shape": [], "kind": "text"}
    elif isinstance(feat, tfds.features.Image):
        out[name] = {"dtype": "uint8", "shape": list(feat.shape), "kind": "image"}
    elif isinstance(feat, tfds.features.Tensor):  # Scalar is a Tensor too
        out[name] = {"dtype": np.dtype(feat.np_dtype).name, "shape": list(feat.shape),
                     "kind": "tensor"}
    else:
        out[name] = {"dtype": type(feat).__name__, "shape": [], "kind": "other"}
    return out


class RLDSSource:
    def __init__(self, src: str | Path, split: str = "train"):
        tfds = _tfds()
        self.root = find_dataset_dir(src)
        try:
            self.builder = tfds.builder_from_directory(str(self.root))
        except Exception as e:  # TFDS raises many types for unreadable metadata
            raise RLDSFormatError(f"{self.root}: cannot read TFDS metadata: {e}") from e
        feats = self.builder.info.features
        if "steps" not in feats:
            raise RLDSFormatError("no 'steps' feature: not an RLDS dataset")
        self.split = split
        if split not in self.builder.info.splits:
            raise RLDSFormatError(f"split {split!r} not found; have "
                                  f"{sorted(self.builder.info.splits.keys())}")
        steps = feats["steps"]
        self.step_features = _flatten_features(getattr(steps, "feature", steps))
        missing = [k for k in STRUCTURE if k not in self.step_features]
        if missing:
            raise RLDSFormatError(f"steps lack RLDS fields {missing}")
        self.episode_features = {
            META + k: v for k, v in (_flatten_features(feats["episode_metadata"]).items()
                                     if "episode_metadata" in feats else [])}

    @property
    def name(self) -> str:
        return f"{self.builder.info.name}:{self.builder.info.version}"

    @property
    def signature(self) -> dict[str, dict[str, Any]]:
        return {**self.step_features, **self.episode_features}

    def episodes(self):
        tfds = _tfds()
        ds = self.builder.as_dataset(split=self.split, shuffle_files=False)
        for ep in tfds.as_numpy(ds):
            steps = [_flatten_values(s) for s in ep["steps"]]
            meta = _flatten_values(ep.get("episode_metadata", {}))
            yield steps, {META + k: v for k, v in meta.items()}

    def describe(self) -> dict[str, Any]:
        fmap = default_field_map(self.signature)
        info = self.builder.info
        return {"format": "rlds", "root": str(self.root), "name": self.name,
                "splits": {k: v.num_examples for k, v in info.splits.items()},
                "features": {k: {**v, "maps_to": fmap[k]} for k, v in self.signature.items()}}


def _flatten_values(d: Any, prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flatten_values(v, f"{prefix}{k}/"))
        else:
            out[f"{prefix}{k}"] = v
    return out


def default_field_map(sig: dict[str, dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    meta_keys = [k for k in sig if k.startswith(META)]
    origin = next((k for k in (META + "episode_id", META + "file_path") if k in sig), None)
    for name, f in sig.items():
        kind, shape = f["kind"], f["shape"]
        if name in STRUCTURE:
            out[name] = name
        elif name in meta_keys:
            if name == META + "invalid":
                out[name] = "invalid"
            elif name == origin:
                out[name] = "origin"
            else:
                out[name] = "metadata"
        elif name in ("action", "reward", "discount"):
            out[name] = name
        elif name == "timestamp" and kind == "tensor" and not shape:
            out[name] = "time"
        elif name == "language_instruction" and kind == "text":
            out[name] = "task"
        elif name.startswith("observation/") and kind == "tensor" and len(shape) <= 1:
            out[name] = "observation:" + name[len("observation/"):].replace("/", ".")
        elif name == "observation" and kind == "tensor" and len(shape) <= 1:
            out[name] = "observation:state"
        else:
            out[name] = "unsupported"
    return out


def _spec(f: dict[str, Any]) -> FieldSpec:
    return FieldSpec(dtype=f["dtype"], shape=tuple(f["shape"]))


def _text(v: Any) -> str:
    return v.decode(errors="replace") if isinstance(v, bytes) else str(v)


def import_rlds(src: str | Path, archive: str | Path, *, source_id: str | None = None,
                field_map: dict[str, str] | None = None, fps: float | None = None,
                tfds_split: str = "train", last_step_action: str = "drop",
                mode: str = "demonstration", action_source: str = "unknown",
                split: str = "train", dataset_id: str = "default",
                schema: SourceSchema | None = None) -> ImportReport:
    """Import an RLDS (TFDS) dataset. Re-running it is idempotent."""
    if last_step_action not in ("drop", "keep"):
        raise ValueError("last_step_action must be 'drop' or 'keep'")
    source = RLDSSource(src, split=tfds_split)
    layout = Layout(archive)
    layout.init()
    source_id = source_id or "rlds-" + re.sub(r"[^A-Za-z0-9_.-]+", "-",
                                              source.builder.info.name)
    sig = source.signature
    fmap = resolve_field_map(layout, source_id, sig, default_field_map(sig), field_map)
    for k in STRUCTURE:
        if fmap.get(k) != k:
            raise SchemaError(f"{k} must stay mapped to itself (RLDS episode structure)")
    if "time" not in fmap.values() and fps is None:
        raise RLDSFormatError("RLDS steps have no timestamp: pass fps= (time is never guessed)")
    found = schema_from_map(source_id, {k: _spec(f) for k, f in sig.items()
                                         if f["kind"] == "tensor"}, fmap)
    given = schema if schema and schema.schema_hash != found.schema_hash else None
    schema = adopt_schema(found, schema)
    save_schema(layout, source_id, schema)
    remember_field_map(layout, source_id, sig, fmap)
    rev = revision_hash(fmap, action_source=action_source, fps=fps,
                        last_step_action=last_step_action,
                        **({"schema": given.schema_hash} if given else {}))
    report = ImportReport(import_id=new_id(), source_id=source_id, source_path=str(source.root))
    journal = Journal(layout.journal)
    try:
        for idx, (steps, meta) in enumerate(source.episodes()):
            _import_episode(idx, steps, meta, source, layout, journal, schema, fmap, rev,
                            report, fps=fps, last_step_action=last_step_action,
                            source_id=source_id, mode=mode, action_source=action_source,
                            split=split, dataset_id=dataset_id)
    finally:
        journal.close()
    files = sorted(p for p in source.root.iterdir() if p.is_file())
    save_import_record(layout, report, format="rlds", dataset=source.name,
                       tfds_split=tfds_split, field_map=fmap, field_map_hash=rev,
                       features=sig, fps=fps,
                       file_sha256={p.name: sha256_file(p) for p in files})
    return report


def _import_episode(idx: int, steps: list[dict[str, Any]], emeta: dict[str, Any],
                    source: RLDSSource, layout: Layout, journal: Journal,
                    schema: SourceSchema, fmap: dict[str, str], rev: str,
                    report: ImportReport, **opts: Any) -> None:
    where = f"{source.split}[{idx}]"

    def fail(kind: str, code: str, msg: str, **kw: Any) -> None:
        report.fail(kind, code, msg, idx, path=where, **kw)

    n = len(steps)
    if n == 0:
        return fail("incomplete", "MISSING_PART", "episode has no steps")
    first = [bool(s["is_first"]) for s in steps]
    last = [bool(s["is_last"]) for s in steps]
    term = [bool(s["is_terminal"]) for s in steps]
    if not first[0] or any(first[1:]):
        return fail("rejected", "BAD_STRUCTURE", "is_first must be true on step 0 only",
                    field="is_first")
    if not last[-1]:
        return fail("incomplete", "MISSING_PART", "episode ends without is_last",
                    field="is_last", expected="is_last on the final step",
                    fix="the episode was cut while writing; re-export it from the source")
    if any(last[:-1]) or any(term[:-1]):
        return fail("rejected", "BAD_STRUCTURE", "is_last / is_terminal before the final step",
                    field="is_last")
    terminal = term[-1]

    time_key = next((k for k, t in fmap.items() if t == "time"), None)
    if time_key:
        ts = np.asarray([s[time_key] for s in steps], dtype=np.float64)
        if not (np.all(np.isfinite(ts)) and not np.any(np.diff(ts) < 0)):
            return fail("rejected", "BAD_TIMESTAMP", "timestamps are not finite and increasing",
                        field=time_key)
        ts = ts - ts[0]
    else:
        ts = np.arange(n, dtype=np.float64) / float(opts["fps"])

    action_key = next(k for k, t in fmap.items() if t == "action")
    reward_key = next((k for k, t in fmap.items() if t == "reward"), None)
    discount_key = next((k for k, t in fmap.items() if t == "discount"), None)
    task_key = next((k for k, t in fmap.items() if t == "task"), None)
    obs = {k: t.split(":", 1)[1] for k, t in fmap.items() if t.startswith("observation:")}
    rows = []
    for i, s in enumerate(steps):
        is_final = i == n - 1
        carries_action = not is_final or opts["last_step_action"] == "keep"
        ends = i >= n - 2  # last transition and final observation carry the end flags
        step = {
            "observation": {k: s[name] for name, k in obs.items()},
            "action_sent": s[action_key] if carries_action else None,
            "action_source": opts["action_source"],
            "reward": float(s[reward_key]) if reward_key and carries_action else None,
            "discount": float(s[discount_key]) if discount_key and carries_action else None,
            "terminated": bool(ends and terminal),
            "truncated": bool(ends and not terminal),
            "is_last": is_final,
        }
        row, err, bad_field = coerce_or_issue(schema, step, i)
        if row is None:
            src_field = next((name for name, k in obs.items()
                              if bad_field == f"observation.{k}"), None)
            if bad_field == "action_sent":
                src_field = action_key
            return fail("rejected", "BAD_VALUE", err, field=src_field or bad_field,
                        expected="finite values of the declared shape",
                        fix="fix or drop this episode in the source dataset")
        row["seq"] = i
        row["t_ns"] = int(round(float(ts[i]) * 1e9))
        rows.append(row)

    origin_key = next((k for k, t in fmap.items() if t == "origin"), None)
    if origin_key is not None and _text(emeta.get(origin_key, "")):
        origin_id = f"rlds:{source.builder.info.name}:{_text(emeta[origin_key])}"
    else:
        arrays = {name: np.asarray([s[name] for s in steps])
                  for name, t in fmap.items()
                  if t not in ("ignore", "metadata", "task", "origin", "invalid")
                  and not name.startswith(META)}
        origin_id = "rlds:" + content_hash(arrays, {"source_id": opts["source_id"]})
    episode_id = episode_id_for(origin_id, rev)
    report.episode_map[idx] = episode_id
    invalid_key = next((k for k, t in fmap.items() if t == "invalid"), None)
    invalid = bool(invalid_key and emeta.get(invalid_key))
    if layout.episode_file(episode_id).exists():
        report.duplicate.append(episode_id)
        return

    metadata = {k[len(META):]: _plain(emeta[k]) for k, t in fmap.items()
                if t in ("metadata", "origin") and k in emeta}
    meta = base_meta(
        episode_id=episode_id, origin_id=origin_id, rev=rev, schema=schema,
        source_id=opts["source_id"], dataset_id=opts["dataset_id"],
        task=_text(steps[0][task_key]) if task_key else "", mode=opts["mode"],
        split=opts["split"], outcome="unknown",  # RLDS has no success signal
        extra={"episode_metadata": metadata},
        clock_id="rlds-timestamp" if time_key else "fixed-fps",
        import_info={"import_id": report.import_id, "format": "rlds", "dataset": source.name,
                     "tfds_split": source.split, "episode_index": idx, "fps": opts["fps"]})
    meta["end_reason"] = "terminated" if terminal else "truncated"
    if invalid:
        meta["admission"] = {"status": "excluded", "reason": "SOURCE_INVALID"}
    write_imported_episode(layout, journal, schema, meta, rows)
    report.ready.append(episode_id)
    if invalid:
        report.ready.remove(episode_id)
        report.excluded.append(episode_id)
        report.issues.append(ImportIssue(
            "SOURCE_INVALID", "the dataset marks this episode invalid: kept for viewing, "
            "excluded from training", episode_index=idx, path=where, field=invalid_key))


def _plain(v: Any) -> Any:
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v
