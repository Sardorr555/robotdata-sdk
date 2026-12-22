"""Shared import machinery for all formats (spec §10).

Every importer follows the same algorithm:
1. check the source and record what it is (format, version, checksums);
2. show and confirm the field map; a confirmed map is saved per source and reused until the
   source's features change;
3. identify each attempt by its original id or, failing that, by a hash of its content
   (never by path or import time): the same map returns the existing record, a new map makes
   a derived revision with the same origin id;
4. finish with counts of ready / duplicate / incomplete / rejected / excluded attempts and,
   for every error, the path, field, expected value and how to fix it. Good attempts are
   imported even when others fail.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from robotdata_sdk._util import (
    atomic_write_json,
    canonical_json,
    read_json,
    sha256_bytes,
    utc_now_iso,
)
from robotdata_sdk._version import __version__
from robotdata_sdk.schema import FieldSpec, SchemaError, SourceSchema
from robotdata_sdk.storage import Journal, Layout, PartWriter, write_manifest

ID_NAMESPACE = uuid.UUID("6f1c7b0e-2d4a-4d8e-9a51-6a2f6b0c9e11")

# Targets a field map can use, besides "observation:<key>" and format-specific ones.
COMMON_TARGETS = ("action", "reward", "discount", "done", "success", "time", "task",
                  "ignore", "unsupported")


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
    excluded: list[str] = field(default_factory=list)
    issues: list[ImportIssue] = field(default_factory=list)
    warnings: list[ImportIssue] = field(default_factory=list)
    episode_map: dict[int, str] = field(default_factory=dict)

    @property
    def counts(self) -> dict[str, int]:
        return {"ready": len(self.ready), "duplicate": len(self.duplicate),
                "incomplete": len(self.incomplete), "rejected": len(self.rejected),
                "excluded": len(self.excluded)}

    @property
    def errors(self) -> int:
        return len(self.incomplete) + len(self.rejected) + len(self.excluded)

    def fail(self, kind: str, code: str, message: str, episode_index: int,
             **kw: Any) -> None:
        self.issues.append(ImportIssue(code, message, episode_index=episode_index, **kw))
        (self.incomplete if kind == "incomplete" else self.rejected).append(episode_index)

    def to_dict(self) -> dict[str, Any]:
        return {
            "import_id": self.import_id, "source_id": self.source_id,
            "source_path": self.source_path, "counts": self.counts,
            "ready": self.ready, "duplicate": self.duplicate,
            "incomplete": self.incomplete, "rejected": self.rejected,
            "excluded": self.excluded,
            "issues": [i.to_dict() for i in self.issues],
            "warnings": [i.to_dict() for i in self.warnings],
            "episode_map": {str(k): v for k, v in sorted(self.episode_map.items())},
        }


# --------------------------------------------------------------------------- field maps


def features_hash(signature: dict[str, dict[str, Any]]) -> str:
    slim = {k: {"dtype": str(f.get("dtype")), "shape": list(f.get("shape") or [])}
            for k, f in signature.items()}
    return sha256_bytes(canonical_json(slim))


def resolve_field_map(layout: Layout, source_id: str, signature: dict[str, dict[str, Any]],
                      default: dict[str, str], given: dict[str, str] | None) -> dict[str, str]:
    """Explicit map > saved map for this source (same features) > default map."""
    saved_path = layout.root / "sources" / source_id / "fieldmap.json"
    fhash = features_hash(signature)
    if given is not None:
        fmap = {**default, **given}
    elif saved_path.exists():
        saved = read_json(saved_path)
        if saved["features_hash"] != fhash:
            raise SchemaError(
                f"source {source_id!r} was imported with different features before; "
                "pass an explicit field map (or another source id) to confirm the new mapping")
        fmap = saved["field_map"]
    else:
        fmap = dict(default)
    unknown = set(fmap) - set(signature)
    if unknown:
        raise SchemaError(f"field map names features that are not in the source: "
                          f"{sorted(unknown)}")
    unsupported = sorted(k for k, t in fmap.items() if t == "unsupported")
    if unsupported:
        raise SchemaError(
            f"features with no supported mapping: {unsupported}. Map them to 'ignore' "
            "explicitly to import without them (their data will not be imported)")
    return fmap


def remember_field_map(layout: Layout, source_id: str, signature: dict[str, dict[str, Any]],
                       fmap: dict[str, str]) -> None:
    """Save the confirmed map once the import has accepted it (reused next time)."""
    atomic_write_json(layout.root / "sources" / source_id / "fieldmap.json", {
        "features_hash": features_hash(signature), "field_map": fmap,
        "saved_at_utc": utc_now_iso()})


def schema_from_map(name: str, specs: dict[str, FieldSpec], fmap: dict[str, str]) -> SourceSchema:
    obs: dict[str, FieldSpec] = {}
    action: FieldSpec | None = None
    for feat, target in fmap.items():
        if target == "action":
            action = specs[feat]
        elif target.startswith("observation:"):
            obs[target.split(":", 1)[1]] = specs[feat]
    if action is None:
        raise SchemaError("field map has no action; map one feature to 'action'")
    if not obs:
        raise SchemaError("field map has no observation fields")
    return SourceSchema(name=name, observation=obs, action=action)


def adopt_schema(found: SourceSchema, want: SourceSchema | None) -> SourceSchema:
    """Take the dataset's own schema (its units, names and numeric types) when the imported
    signals fit it, so that both train together. Raises SchemaError with every difference."""
    if want is None:
        return found
    a, b = ({**{f"observation.{k}": v for k, v in s.observation.items()}, "action": s.action}
            for s in (found, want))
    problems = [f"{k} is missing" for k in b if k not in a]
    problems += [f"{k} is not in the dataset" for k in a if k not in b]
    for k in a.keys() & b.keys():
        if a[k].shape != b[k].shape:
            problems.append(f"{k} has shape {list(a[k].shape)}, the dataset has "
                            f"{list(b[k].shape)}")
        elif np.dtype(a[k].dtype).kind != np.dtype(b[k].dtype).kind:
            problems.append(f"{k} is {a[k].dtype}, the dataset has {b[k].dtype}")
    if problems:
        raise SchemaError("the signals do not fit the dataset: " + "; ".join(sorted(problems)))
    return want


def revision_hash(fmap: dict[str, str], **meaning: Any) -> str:
    """What the values mean is part of the revision: same map + same meaning -> same record."""
    return sha256_bytes(canonical_json({"field_map": fmap, **meaning}))


# --------------------------------------------------------------------------- identity


def content_hash(arrays: dict[str, np.ndarray], extra: dict[str, Any]) -> str:
    """Deterministic hash of an attempt's content, independent of path and import time."""
    h = [name + ":" + sha256_bytes(np.ascontiguousarray(arrays[name]).tobytes())
         for name in sorted(arrays)]
    h.append(canonical_json(extra).decode())
    return sha256_bytes("\n".join(h).encode())


def episode_id_for(origin_id: str, rev: str) -> str:
    return str(uuid.uuid5(ID_NAMESPACE, origin_id + ":" + rev))


# --------------------------------------------------------------------------- writing


def base_meta(*, episode_id: str, origin_id: str, rev: str, schema: SourceSchema,
              source_id: str, dataset_id: str, task: str, mode: str, split: str,
              outcome: str, import_info: dict[str, Any], extra: dict[str, Any] | None = None,
              clock_id: str = "source-timestamp") -> dict[str, Any]:
    return {
        "episode_id": episode_id, "project_id": "local", "dataset_id": dataset_id,
        "session_id": None, "source_id": source_id, "robot_id": None, "sim_id": None,
        "schema_hash": schema.schema_hash, "task": task, "mode": mode, "split": split,
        "policy_id": None, "policy_hash": None, "origin_id": origin_id, "revision": rev[:12],
        "started_at_utc": None, "clock_id": clock_id, "sdk_version": __version__,
        "status": "ready", "end_reason": "imported", "outcome": outcome,
        "dropped_steps": 0, "ended_at_utc": None, "extra": extra or {},
        "import": import_info,
    }


def write_imported_episode(layout: Layout, journal: Journal, schema: SourceSchema,
                           meta: dict[str, Any], rows: list[dict[str, Any]],
                           streams: list[dict[str, Any]] | None = None) -> None:
    """Write converted rows as parts, then the manifest, then episode.json (last = commit)."""
    writer = PartWriter(layout, meta["episode_id"], schema)
    for r in rows:
        writer.add(r, 0.0)
        if writer.approx_bytes >= 16 * 1024 * 1024:
            info = writer.write()
            if info is not None:
                journal.add_part(meta["episode_id"], info)
    info = writer.write()
    if info is not None:
        journal.add_part(meta["episode_id"], info)
    write_manifest(layout, meta, writer.parts, seq_count=len(rows), dropped=0,
                   streams=streams or [])
    atomic_write_json(layout.episode_file(meta["episode_id"]), meta)


def save_import_record(layout: Layout, report: ImportReport, **extra: Any) -> None:
    atomic_write_json(layout.root / "imports" / f"{report.import_id}.json", {
        **report.to_dict(), **extra, "imported_at_utc": utc_now_iso(),
        "sdk_version": __version__,
    })


def coerce_or_issue(schema: SourceSchema, step: dict[str, Any], i: int
                    ) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Validate one step; return (row, None, None) or (None, error text, field name)."""
    try:
        return schema.coerce_step(step), None, None
    except SchemaError as e:
        text = str(e)
        field_name = text.split(":", 1)[0] if ":" in text else None
        return None, f"frame {i}: {text}", field_name


def check_time(ts: np.ndarray) -> bool:
    return bool(np.all(np.isfinite(ts)) and not np.any(np.diff(ts) < 0))
