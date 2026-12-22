"""HDF5 episodes, one episode per file (ALOHA / ACT style; spec §10).

Default profile::

    /observations/qpos                 (T, D)          -> observation.state
    /observations/<name>               (T,) or (T, D)  -> observation.<name>
    /observations/images/<camera>      (T, H, W, 3) u8 -> camera, referenced in place
    /action                            (T, A)          -> action_sent
    /reward                            (T,)            -> reward
    /timestamps                        (T,) seconds    -> time (else pass fps=)

Other datasets need a decision in the field map (``"ignore"`` or an observation key).
Safety (spec §18): external links, virtual datasets and external raw storage are refused, and
files are only read, never executed. Time is never guessed: without /timestamps or an explicit
fps the episode is rejected.
"""

from __future__ import annotations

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
    check_time,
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
from robotdata_sdk.schema import FieldSpec, SourceSchema
from robotdata_sdk.storage import Journal, Layout, save_schema

try:
    import h5py
except ImportError as e:  # pragma: no cover
    raise ImportError("HDF5 support needs: pip install 'robotdata-sdk[hdf5]'") from e

EXTENSIONS = (".hdf5", ".h5")
MAX_DATASET_BYTES = 8 * 2**30  # refuse absurd numeric datasets (images are not loaded)


class HDF5FormatError(ValueError):
    """The path holds no readable HDF5 episodes."""


class UnsafeHDF5(ValueError):
    """The file uses links or storage that could read outside it."""


def _natural_key(p: Path) -> list[Any]:
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name)]


def episode_files(src: str | Path) -> list[Path]:
    src = Path(src)
    if src.is_file():
        return [src]
    files = [p for p in src.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file()]
    if not files:
        raise HDF5FormatError(f"{src}: no *.hdf5 / *.h5 files")
    return sorted(files, key=lambda p: (str(p.parent), _natural_key(p)))


def _walk(group: h5py.Group, prefix: str = "") -> dict[str, h5py.Dataset]:
    """All datasets by absolute path. Raises UnsafeHDF5 on external links or storage."""
    out: dict[str, h5py.Dataset] = {}
    for name in group:
        link = group.get(name, getlink=True)
        path = f"{prefix}/{name}"
        if isinstance(link, h5py.ExternalLink):
            raise UnsafeHDF5(f"{path} is an external link to {link.filename}")
        if isinstance(link, h5py.SoftLink):
            continue  # do not follow: avoids cycles and double counting
        obj = group[name]
        if isinstance(obj, h5py.Group):
            out.update(_walk(obj, path))
        elif isinstance(obj, h5py.Dataset):
            if obj.is_virtual:
                raise UnsafeHDF5(f"{path} is a virtual dataset")
            if obj.external:
                raise UnsafeHDF5(f"{path} stores its data in external files")
            out[path] = obj
    return out


def signature(datasets: dict[str, h5py.Dataset]) -> dict[str, dict[str, Any]]:
    """Per-step description: dtype and shape without the time dimension."""
    return {p: {"dtype": str(d.dtype), "shape": list(d.shape[1:])}
            for p, d in sorted(datasets.items())}


def default_field_map(sig: dict[str, dict[str, Any]]) -> dict[str, str]:
    out: dict[str, str] = {}
    for path, f in sig.items():
        dtype, shape = f["dtype"], f["shape"]
        numeric = np.dtype(dtype).kind in "biuf" if dtype != "object" else False
        if path == "/action":
            out[path] = "action"
        elif path == "/timestamps":
            out[path] = "time"
        elif path == "/reward":
            out[path] = "reward"
        elif path.startswith("/observations/images/") and len(shape) == 3 and dtype == "uint8":
            out[path] = "camera:" + path.rsplit("/", 1)[1]
        elif path == "/observations/qpos" and numeric and len(shape) <= 1:
            out[path] = "observation:state"
        elif path.startswith("/observations/") and numeric and len(shape) <= 1 \
                and path.count("/") == 2:
            out[path] = "observation:" + path.rsplit("/", 1)[1]
        else:
            out[path] = "unsupported"
    return out


def _spec(f: dict[str, Any]) -> FieldSpec:
    return FieldSpec(dtype=f["dtype"], shape=tuple(f["shape"]))


def describe_hdf5(src: str | Path, preview_steps: int = 5) -> dict[str, Any]:
    files = episode_files(src)
    with h5py.File(files[0], "r") as h:
        ds = _walk(h)
        sig = signature(ds)
        lengths = {p: d.shape[0] if d.shape else None for p, d in ds.items()}
        attrs = {k: _plain(v) for k, v in h.attrs.items()}
        first = {p: _plain(d[:preview_steps]) for p, d in ds.items()
                 if d.shape and d.ndim <= 2 and d.dtype.kind in "biuf"}
    fmap = default_field_map(sig)
    return {"format": "hdf5", "root": str(Path(src).resolve()), "files": len(files),
            "first_file": files[0].name, "attrs": attrs, "preview": first,
            "datasets": {p: {**sig[p], "length": lengths[p], "maps_to": fmap[p]} for p in sig}}


def _plain(v: Any) -> Any:
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def import_hdf5(src: str | Path, archive: str | Path, *, source_id: str | None = None,
                field_map: dict[str, str] | None = None, fps: float | None = None,
                task: str | None = None, mode: str = "demonstration",
                action_source: str = "unknown", split: str = "train",
                dataset_id: str = "default",
                schema: SourceSchema | None = None) -> ImportReport:
    """Import HDF5 episode files. Re-running it is idempotent."""
    src = Path(src).resolve()
    files = episode_files(src)
    root = src if src.is_dir() else src.parent
    layout = Layout(archive)
    layout.init()
    source_id = source_id or "hdf5-" + re.sub(r"[^A-Za-z0-9_.-]+", "-", root.name)
    try:
        with h5py.File(files[0], "r") as h:
            sig = signature(_walk(h))
    except UnsafeHDF5 as e:
        raise HDF5FormatError(f"{files[0].name}: {e}") from e
    fmap = resolve_field_map(layout, source_id, sig, default_field_map(sig), field_map)
    if "time" not in fmap.values() and fps is None:
        raise HDF5FormatError("no /timestamps in the files: pass fps= (time is never guessed)")
    found = schema_from_map(source_id, {p: _spec(f) for p, f in sig.items()}, fmap)
    given = schema if schema and schema.schema_hash != found.schema_hash else None
    schema = adopt_schema(found, schema)
    save_schema(layout, source_id, schema)
    remember_field_map(layout, source_id, sig, fmap)
    rev = revision_hash(fmap, action_source=action_source, fps=fps,
                        **({"schema": given.schema_hash} if given else {}))
    report = ImportReport(import_id=new_id(), source_id=source_id, source_path=str(root))
    journal = Journal(layout.journal)
    try:
        for idx, path in enumerate(files):
            _import_file(path, root, idx, layout, journal, schema, fmap, sig, rev, report,
                         fps=fps, task=task, source_id=source_id, mode=mode,
                         action_source=action_source, split=split, dataset_id=dataset_id)
    finally:
        journal.close()
    save_import_record(layout, report, format="hdf5", field_map=fmap, field_map_hash=rev,
                       features=sig, fps=fps, files=[p.relative_to(root).as_posix()
                                                     for p in files])
    return report


def _import_file(path: Path, root: Path, idx: int, layout: Layout, journal: Journal,
                 schema: SourceSchema, fmap: dict[str, str], sig: dict[str, Any], rev: str,
                 report: ImportReport, **opts: Any) -> None:
    rel = path.relative_to(root).as_posix()

    def fail(kind: str, code: str, msg: str, **kw: Any) -> None:
        report.fail(kind, code, msg, idx, path=rel, **kw)

    try:
        h = h5py.File(path, "r")
    except OSError as e:
        return fail("rejected", "DECODE_FAILED", f"not a readable HDF5 file: {e}",
                    fix="the file is damaged or not HDF5; restore it")
    with h:
        try:
            datasets = _walk(h)
        except UnsafeHDF5 as e:
            return fail("rejected", "UNSAFE_FILE", str(e),
                        fix="copy the referenced data into the file itself")
        this_sig = signature(datasets)
        for p, target in fmap.items():
            if target == "ignore":
                continue
            if p not in this_sig:
                return fail("rejected", "SCHEMA_MISMATCH", f"dataset {p} is missing", field=p)
            if this_sig[p] != sig[p]:
                return fail("rejected", "SCHEMA_MISMATCH", f"{p} is {this_sig[p]}",
                            field=p, expected=str(sig[p]))
        mapped = {p: datasets[p] for p, t in fmap.items() if t != "ignore"}
        lengths = {p: d.shape[0] for p, d in mapped.items()}
        n = lengths[next(p for p, t in fmap.items() if t == "action")]
        for p, length in lengths.items():
            if length != n:
                return fail("incomplete", "MISSING_PART", f"{p} has {length} steps, action "
                            f"has {n}", field=p, expected=f"{n} steps",
                            fix="the recording was cut short; re-record or trim the episode")
        if n == 0:
            return fail("incomplete", "MISSING_PART", "episode has no steps")
        numeric = {p: d for p, d in mapped.items() if not fmap[p].startswith("camera:")}
        for p, d in numeric.items():
            if d.size * d.dtype.itemsize > MAX_DATASET_BYTES:
                return fail("rejected", "TOO_LARGE", f"{p} is larger than the import limit",
                            field=p)
        arrays = {p: d[()] for p, d in numeric.items()}

    time_path = next((p for p, t in fmap.items() if t == "time"), None)
    if time_path is not None:
        ts = np.asarray(arrays[time_path], dtype=np.float64).reshape(-1)
        if not check_time(ts):
            return fail("rejected", "BAD_TIMESTAMP", "timestamps are not finite and increasing",
                        field=time_path, expected="non-decreasing seconds")
        ts = ts - ts[0]
    else:
        ts = np.arange(n, dtype=np.float64) / float(opts["fps"])

    action_path = next(p for p, t in fmap.items() if t == "action")
    reward_path = next((p for p, t in fmap.items() if t == "reward"), None)
    obs_paths = {p: t.split(":", 1)[1] for p, t in fmap.items() if t.startswith("observation:")}
    rows = []
    for i in range(n):
        step = {
            "observation": {k: arrays[p][i] for p, k in obs_paths.items()},
            "action_sent": arrays[action_path][i],
            "action_source": opts["action_source"],
            "reward": None if reward_path is None else float(np.asarray(arrays[reward_path][i])
                                                             .reshape(-1)[0]),
            "is_last": i == n - 1,
        }
        row, err, bad_field = coerce_or_issue(schema, step, i)
        if row is None:
            src_field = next((p for p, k in obs_paths.items()
                              if bad_field == f"observation.{k}"), None)
            if bad_field == "action_sent":
                src_field = action_path
            return fail("rejected", "BAD_VALUE", err, field=src_field or bad_field,
                        expected="finite values of the declared shape",
                        fix="fix or drop this episode in the source file")
        row["seq"] = i
        row["t_ns"] = int(round(float(ts[i]) * 1e9))
        rows.append(row)

    digest, size = sha256_file(path), path.stat().st_size
    streams = [{
        "stream_id": t.split(":", 1)[1], "kind": "hdf5_images", "uri": path.as_posix(),
        "source_rel": rel, "hdf5_path": p, "sha256": digest, "bytes": size, "frames": n,
        "shape": sig[p]["shape"],
    } for p, t in sorted(fmap.items()) if t.startswith("camera:")]

    hashed = {p: np.asarray(a) for p, a in arrays.items()}
    origin_id = "hdf5:" + content_hash(hashed, {
        "source_id": opts["source_id"],
        "cameras": [(s["stream_id"], s["hdf5_path"], digest) for s in streams]})
    episode_id = episode_id_for(origin_id, rev)
    report.episode_map[idx] = episode_id
    if layout.episode_file(episode_id).exists():
        report.duplicate.append(episode_id)
        return
    with h5py.File(path, "r") as h:
        attrs = {k: _plain(v) for k, v in h.attrs.items()}
    meta = base_meta(
        episode_id=episode_id, origin_id=origin_id, rev=rev, schema=schema,
        source_id=opts["source_id"], dataset_id=opts["dataset_id"],
        task=opts["task"] or path.parent.name, mode=opts["mode"], split=opts["split"],
        outcome="unknown", extra={"hdf5_attrs": attrs},
        clock_id="hdf5-timestamps" if time_path else "fixed-fps",
        import_info={"import_id": report.import_id, "format": "hdf5", "episode_index": idx,
                     "file": rel, "fps": opts["fps"]})
    write_imported_episode(layout, journal, schema, meta, rows, streams)
    report.ready.append(episode_id)


__all__ = ["HDF5FormatError", "ImportIssue", "describe_hdf5", "episode_files", "import_hdf5"]
