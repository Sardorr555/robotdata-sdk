"""Immutable dataset snapshots for a growing dataset (spec §12).

A snapshot is a fixed list of references to attempts (and [from, to) ranges) admitted to
training, with the hashes of every file they need and of the action mask. The composition hash
is computed over canonical UTF-8 JSON without creation time, author or temporary paths, and
includes the rule and transforms: publishing the same composition again returns the existing
snapshot. ``latest`` moves atomically, and only after the full manifest is on disk.

Layout::

    snapshots/<snapshot_id>.json       manifest (immutable)
    snapshots/<snapshot_id>.sha256     checksum of the full manifest
    snapshots/latest.json              {"snapshot_id": ...}
    snapshots/history.jsonl            publish / revert events
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from robotdata_sdk._util import (
    atomic_write_bytes,
    atomic_write_json,
    canonical_json,
    read_json,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from robotdata_sdk._version import __version__
from robotdata_sdk.quality import (
    FACT_COLUMNS,
    Admission,
    Rule,
    evaluate,
    group_splits,
    local_author,
    mask_hash,
    pin_splits,
    pinned_splits,
    revoked_ids,
    target_mask,
)

if TYPE_CHECKING:
    from robotdata_sdk.dataset import Dataset

SNAPSHOT_VERSION = 1
IDENTITY_TRANSFORM = sha256_bytes(b"identity")
REMOTE_MARKER = "remote.json"  # the folder is a copy of a server dataset (see remote.py)
SAMPLING = "uniform_without_replacement"


class PublishError(RuntimeError):
    """Nothing was published (e.g. empty train, schema needs an explicit decision)."""


class SnapshotUnavailable(RuntimeError):
    """A file a snapshot needs is missing, changed or revoked: reading must stop."""

    def __init__(self, message: str, problems: list[dict[str, Any]]):
        super().__init__(message)
        self.problems = problems


@dataclass
class Snapshot:
    manifest: dict[str, Any]
    path: Path

    @property
    def id(self) -> str:
        return self.manifest["snapshot_id"]

    @property
    def composition_hash(self) -> str:
        return self.manifest["composition_hash"]

    @property
    def schema_hash(self) -> str:
        return self.manifest["schema_hash"]

    @property
    def rows(self) -> list[dict[str, Any]]:
        return self.manifest["rows"]

    def rows_for(self, split: str = "train") -> list[dict[str, Any]]:
        return [r for r in self.rows if r["split"] == split]

    @property
    def manifest_sha256(self) -> str:
        return self.path.with_suffix(".sha256").read_text().strip()

    def __repr__(self) -> str:
        counts = Counter(r["split"] for r in self.rows)
        return f"Snapshot({self.id}, {dict(counts)}, parent={self.manifest.get('parent_id')})"


@dataclass
class PublishResult:
    snapshot: Snapshot | None
    created: bool
    admissions: dict[str, Admission] = field(default_factory=dict)
    excluded: dict[str, list[str]] = field(default_factory=dict)
    review: dict[str, list[str]] = field(default_factory=dict)
    not_ready: dict[str, list[str]] = field(default_factory=dict)
    message: str = ""


def _snap_dir(ds: Dataset) -> Path:
    d = ds.root / "snapshots"
    d.mkdir(exist_ok=True)
    return d


def load(ds: Dataset, snapshot_id: str) -> Snapshot:
    p = _snap_dir(ds) / f"{snapshot_id}.json"
    if not p.exists():
        raise KeyError(f"snapshot {snapshot_id} not found")
    data = p.read_bytes()
    want = p.with_suffix(".sha256").read_text().strip()
    if sha256_bytes(data) != want:
        raise SnapshotUnavailable(f"snapshot {snapshot_id} manifest checksum mismatch",
                                  [{"code": "HASH_MISMATCH", "path": str(p)}])
    return Snapshot(json.loads(data), p)


def latest(ds: Dataset) -> Snapshot | None:
    p = _snap_dir(ds) / "latest.json"
    return load(ds, read_json(p)["snapshot_id"]) if p.exists() else None


def history(ds: Dataset) -> list[dict[str, Any]]:
    p = _snap_dir(ds) / "history.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line]


def list_snapshots(ds: Dataset) -> list[Snapshot]:
    out = [load(ds, p.stem) for p in sorted(_snap_dir(ds).glob("snap-*.json"))]
    return sorted(out, key=lambda s: s.manifest["created_at"])


def _row_for(ds: Dataset, adm: Admission) -> dict[str, Any]:
    ep = ds.episode(adm.episode_id)
    return make_row(ep.meta, ep.manifest, ep.read(columns=FACT_COLUMNS), adm)


def make_row(meta: dict[str, Any], m: dict[str, Any], table: Any, adm: Admission
             ) -> dict[str, Any]:
    """One snapshot row: the admitted range with its files, steps and target mask."""
    t = table["t_ns"].to_pylist()
    from_ns = adm.from_ns if adm.from_ns is not None else 0
    to_ns = adm.to_ns if adm.to_ns is not None else (t[-1] + 1 if t else 0)
    in_range = [i for i, x in enumerate(t) if from_ns <= x < to_ns]
    mask = target_mask(table, meta, adm.mask_kind)
    sub = mask[in_range] if in_range else mask[:0]
    files = [{"path": p["path"], "sha256": p["sha256"], "bytes": p["bytes"]}
             for p in m["parts"]]
    files += [{"path": s["uri"], "sha256": s["sha256"], "bytes": s["bytes"]}
              for s in m.get("streams", [])]
    return {
        "origin_id": meta.get("origin_id") or adm.episode_id,
        "episode_id": adm.episode_id,
        "revision": meta.get("revision") or "r0",
        "from_ns": int(from_ns), "to_ns": int(to_ns),
        "split": adm.split,
        "source": f"episodes/{adm.episode_id}",
        "files": sorted(files, key=lambda f: f["path"]),
        "steps": len(in_range),
        "mask": {"kind": adm.mask_kind, "targets": int(sub.sum()), "hash": mask_hash(sub)},
        "manual": bool(adm.manual and adm.decision == "eligible"),
    }


def sort_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=_sort_key)


def _sort_key(r: dict[str, Any]) -> tuple:
    return (r["origin_id"], r["revision"], r["episode_id"], r["from_ns"], r["to_ns"])


def _choose_schema(ds: Dataset, admissions: dict[str, Admission],
                   explicit: str | None) -> str:
    if explicit:
        return explicit
    cur = latest(ds)
    if cur is not None:
        return cur.schema_hash
    hashes = Counter(ds.episode(a.episode_id).meta["schema_hash"]
                     for a in admissions.values() if a.decision == "eligible")
    if not hashes:
        raise PublishError("no eligible attempts to publish")
    top = hashes.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        raise PublishError("eligible attempts use different schemas in equal numbers; pass "
                           "schema_hash= to choose one")
    return top[0][0]


def build_rows(ds: Dataset, rule: Rule, schema_hash: str | None = None
               ) -> tuple[list[dict[str, Any]], dict[str, Admission], str]:
    """Evaluate every attempt for one schema and return snapshot rows for the eligible ones."""
    first = evaluate(ds, rule=rule, schema_hash=None)
    target = _choose_schema(ds, first, schema_hash)
    # an episode finished after the first pass has no state yet and is checked here
    admissions = evaluate(ds, rule=rule, schema_hash=target,
                          file_states={k: a.file_state for k, a in first.items()})
    rows = [_row_for(ds, a) for a in admissions.values() if a.decision == "eligible"]
    rows = [r for r in rows if r["steps"] > 0]
    return sorted(rows, key=_sort_key), admissions, target


def composition_hash(rows: list[dict[str, Any]], schema_hash: str, rule: Rule,
                     transform_hash: str, normalization_hash: str | None) -> str:
    body = {"rows": rows, "schema_hash": schema_hash, "rule_revision": rule.revision,
            "rule_hash": rule.hash, "transform_hash": transform_hash,
            "normalization_hash": normalization_hash, "sampling": SAMPLING}
    return sha256_bytes(canonical_json(body))


def snapshot_id_for(comp: str) -> str:
    return "snap-" + comp[:16]


def snapshot_manifest(rows: list[dict[str, Any]], comp: str, schema_hash: str, rule: Rule, *,
                      dataset_id: str, parent_id: str | None, author: str, reason: str,
                      transform_hash: str = IDENTITY_TRANSFORM,
                      normalization_hash: str | None = None) -> dict[str, Any]:
    """Manifest v1 (spec §12). Shared by local publishing and the Team server."""
    return {
        "snapshot_version": SNAPSHOT_VERSION, "snapshot_id": snapshot_id_for(comp),
        "dataset_id": dataset_id, "parent_id": parent_id, "schema_version": 1,
        "created_at": utc_now_iso(), "author": author, "reason": reason,
        "schema_hash": schema_hash, "rule_revision": rule.revision, "rule": rule.to_dict(),
        "rule_hash": rule.hash, "transform_hash": transform_hash,
        "normalization_hash": normalization_hash, "eval_snapshot_id": None,
        "adapter_version": f"robotdata-sdk {__version__}", "sampling": SAMPLING,
        "composition_hash": comp, "counts": dict(Counter(r["split"] for r in rows)),
        "rows": rows,
    }


class _Lock:
    """Cross-process publish lock (O_EXCL file). A lock older than `stale` s is taken over."""

    def __init__(self, path: Path, timeout: float = 30.0, stale: float = 300.0):
        self.path, self.timeout, self.stale = path, timeout, stale

    def __enter__(self) -> _Lock:
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, str(os.getpid()).encode())
                os.close(fd)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale:
                        self.path.unlink(missing_ok=True)
                        continue
                except FileNotFoundError:
                    continue
                if time.monotonic() > deadline:
                    raise TimeoutError(f"another publish holds {self.path}") from None
                time.sleep(0.05)

    def __exit__(self, *exc: Any) -> None:
        self.path.unlink(missing_ok=True)


def publish(ds: Dataset, *, reason: str = "auto", author: str | None = None,
            rule: Rule | None = None, schema_hash: str | None = None,
            transform_hash: str = IDENTITY_TRANSFORM,
            normalization_hash: str | None = None) -> PublishResult:
    """Collect eligible attempts and publish a snapshot; move ``latest`` if it changed."""
    if (ds.root / REMOTE_MARKER).exists():
        raise PublishError("this folder is a copy of a server dataset; publish on the server")
    rule = rule or ds.rule
    sdir = _snap_dir(ds)
    with _Lock(sdir / ".publish.lock"):
        parent = latest(ds)
        rows, admissions, target = build_rows(ds, rule, schema_hash)
        res = PublishResult(None, False, admissions)
        for ep_id, a in admissions.items():
            if a.decision == "excluded":
                res.excluded[ep_id] = a.reasons
            elif a.decision == "review":
                res.review[ep_id] = a.reasons
            elif a.decision is None:
                res.not_ready[ep_id] = a.reasons
        if not any(r["split"] == "train" for r in rows):
            res.snapshot = parent
            res.message = "empty train: the working version stays"
            if parent is None:
                raise PublishError(res.message.replace("the working version stays",
                                                       "nothing to publish"))
            return res
        comp = composition_hash(rows, target, rule, transform_hash, normalization_hash)
        snap_id = snapshot_id_for(comp)
        existing = sdir / f"{snap_id}.json"
        if existing.exists():
            snap = load(ds, snap_id)
            res.snapshot = snap
            res.message = "composition unchanged"
            if parent is None or parent.id != snap_id:
                _set_latest(ds, snap_id, "republish", author, reason)
            return res
        # pin splits of every origin group that enters a snapshot (spec §12 step 1)
        pin_splits(ds, {r["origin_id"]: r["split"] for r in rows})
        manifest = snapshot_manifest(
            rows, comp, target, rule, dataset_id=ds.dataset_id,
            parent_id=parent.id if parent else None, author=author or "auto", reason=reason,
            transform_hash=transform_hash, normalization_hash=normalization_hash)
        data = json.dumps(manifest, indent=1, sort_keys=True, ensure_ascii=False).encode()
        atomic_write_bytes(existing, data)
        atomic_write_bytes(existing.with_suffix(".sha256"), (sha256_bytes(data) + "\n").encode())
        _set_latest(ds, snap_id, "publish", author, reason)
        res.snapshot, res.created = load(ds, snap_id), True
        res.message = "published"
        return res


def _set_latest(ds: Dataset, snap_id: str, event: str, author: str | None,
                reason: str) -> None:
    sdir = _snap_dir(ds)
    prev = read_json(sdir / "latest.json")["snapshot_id"] if (sdir / "latest.json").exists() \
        else None
    atomic_write_json(sdir / "latest.json", {"snapshot_id": snap_id, "at_utc": utc_now_iso()})
    entry = {"event": event, "snapshot_id": snap_id, "previous": prev, "at_utc": utc_now_iso(),
             "author": author or local_author(), "reason": reason}
    with open(sdir / "history.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


def verify(ds: Dataset, snap: Snapshot, *, deep: bool = True) -> list[dict[str, Any]]:
    """Problems that make the snapshot unreadable: missing/changed files, revocations."""
    problems = []
    revoked = revoked_ids(ds)
    hash_cache: dict[str, str] = {}
    for r in snap.rows:
        if r["episode_id"] in revoked:
            problems.append({"code": "REVOKED", "episode_id": r["episode_id"]})
        for f in r["files"]:
            p = Path(f["path"])
            p = p if p.is_absolute() else ds.root / p
            if not p.exists():
                problems.append({"code": "MISSING_PART", "episode_id": r["episode_id"],
                                 "path": str(p)})
                continue
            if p.stat().st_size != f["bytes"]:
                problems.append({"code": "HASH_MISMATCH", "episode_id": r["episode_id"],
                                 "path": str(p)})
                continue
            if deep:
                digest = hash_cache.get(str(p)) or sha256_file(p)
                hash_cache[str(p)] = digest
                if digest != f["sha256"]:
                    problems.append({"code": "HASH_MISMATCH", "episode_id": r["episode_id"],
                                     "path": str(p)})
    return problems


def require_available(ds: Dataset, snap: Snapshot) -> None:
    problems = verify(ds, snap)
    if problems:
        raise SnapshotUnavailable(
            f"snapshot {snap.id} cannot be read: {len(problems)} problem(s), first: "
            f"{problems[0]['code']} {problems[0].get('path') or problems[0]['episode_id']}",
            problems)


def diff(a: Snapshot | None, b: Snapshot) -> dict[str, Any]:
    """What changed from a to b: ids and ranges added/removed, rule and volume changes."""
    def key(r: dict[str, Any]) -> tuple:
        return (r["episode_id"], r["from_ns"], r["to_ns"], r["split"])

    ra = {key(r): r for r in (a.rows if a else [])}
    rb = {key(r): r for r in b.rows}
    added = [rb[k] for k in sorted(set(rb) - set(ra))]
    removed = [ra[k] for k in sorted(set(ra) - set(rb))]
    return {
        "from": a.id if a else None, "to": b.id,
        "added": [{"episode_id": r["episode_id"], "split": r["split"],
                   "range_ns": [r["from_ns"], r["to_ns"]]} for r in added],
        "removed": [{"episode_id": r["episode_id"], "split": r["split"],
                     "range_ns": [r["from_ns"], r["to_ns"]]} for r in removed],
        "rule_changed": (a.manifest["rule_hash"] if a else None) != b.manifest["rule_hash"],
        "schema_changed": (a.schema_hash if a else None) != b.schema_hash,
        "episodes": {"before": len(ra), "after": len(rb)},
        "steps": {"before": sum(r["steps"] for r in ra.values()),
                  "after": sum(r["steps"] for r in rb.values())},
    }


def revert(ds: Dataset, snapshot_id: str, reason: str, author: str | None = None) -> Snapshot:
    """Make an older composition current again (a new history entry; checks it is readable)."""
    snap = load(ds, snapshot_id)
    with _Lock(_snap_dir(ds) / ".publish.lock"):
        require_available(ds, snap)
        _set_latest(ds, snapshot_id, "revert", author, reason)
    return snap


def split_conflicts(ds: Dataset) -> dict[str, list[str]]:
    """Origin groups whose members declare different splits (for reports)."""
    eps = ds.episodes()
    groups = group_splits(eps, pinned_splits(ds))
    out: dict[str, list[str]] = {}
    for e in eps:
        origin = e.meta.get("origin_id") or e.episode_id
        if e.meta.get("split", "train") != groups.get(origin):
            out.setdefault(origin, []).append(e.episode_id)
    return out
