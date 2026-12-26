"""Command line interface (spec §13): doctor, scan, verify, import, export, review, decide,
publish, snapshots, diff, revert, sync.

watch comes with a later milestone."""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import sys
from pathlib import Path

from robotdata_sdk._version import __version__

OPTIONAL = {
    "gymnasium": "gym",
    "torch": "torch",
    "h5py": "hdf5",
    "tensorflow_datasets": "rlds",
    "av": "video",
    "lerobot": "lerobot",
    "rerun": "viz",
}


def cmd_doctor(args: argparse.Namespace) -> int:
    ok = True
    py = sys.version_info
    py_ok = (3, 10) <= py[:2] <= (3, 12)
    ok &= py_ok
    print(f"robotdata-sdk {__version__}")
    verdict = "ok" if py_ok else "UNSUPPORTED (need 3.10-3.12)"
    print(f"{'python':<21}{platform.python_version()}  {verdict}")
    print(f"{'platform':<21}{platform.system()} {platform.machine()}")
    for mod in ("pyarrow", "numpy"):
        found = importlib.util.find_spec(mod) is not None
        ok &= found
        print(f"{mod:<21}{'ok' if found else 'MISSING (core dependency)'}")
    for mod, extra in OPTIONAL.items():
        found = importlib.util.find_spec(mod) is not None
        hint = f"not installed  (pip install robotdata-sdk[{extra}])"
        print(f"{mod:<21}{'ok' if found else hint}")
    target = Path(args.path or ".")
    if target.exists():
        free = shutil.disk_usage(target).free
        print(f"{'disk':<21}{free / 2**30:.1f} GiB free at {target.resolve()}")
    return 0 if ok else 1


def _open(path: str):
    from robotdata_sdk.dataset import Dataset

    try:
        return Dataset.open(path)
    except FileNotFoundError as e:
        print(f"error: {e}", file=sys.stderr)
        return None


def cmd_scan(args: argparse.Namespace) -> int:
    from robotdata_sdk.adapters.lerobot import LeRobotFormatError, LeRobotSource, is_lerobot_dir

    if is_lerobot_dir(args.path):
        try:
            desc = LeRobotSource(args.path).describe()
        except LeRobotFormatError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        if args.json:
            print(json.dumps(desc, indent=2, ensure_ascii=False, default=str))
            return 0
        print(f"LeRobot {desc['codebase_version']} dataset at {desc['root']}")
        print(f"  {desc['episodes_found']} episodes, {desc['total_frames']} frames, "
              f"{desc['fps']:g} fps, robot {desc['robot_type']}")
        print(f"  cameras: {', '.join(desc['cameras']) or 'none'}")
        print(f"  tasks: {', '.join(desc['tasks'].values()) or 'none'}")
        print("  field map (feature -> target):")
        for name, f in desc["features"].items():
            if f["maps_to"] != "default":
                print(f"    {name:<28} {str(f['dtype']):<8} {str(f['shape']):<14} -> "
                      f"{f['maps_to']}")
        prev = desc.get("preview") or {}
        if "frame_index" in prev:
            print("  first steps of episode 0:")
            for i, fi in enumerate(prev["frame_index"]):
                parts = [f"t={prev['timestamp'][i]:.3f}s"]
                for col in ("observation.state", "action"):
                    if col in prev:
                        v = prev[col][i]
                        v = [round(x, 3) for x in v] if isinstance(v, list) else v
                        parts.append(f"{col}={v}")
                print(f"    #{fi} " + "  ".join(parts))
        unsupported = [n for n, f in desc["features"].items() if f["maps_to"] == "unsupported"]
        if unsupported:
            print(f"  needs a decision: {', '.join(unsupported)} (map to 'ignore' to skip)")
        return 0
    other = _scan_other_formats(args)
    if other is not None:
        return other
    ds = _open(args.path)
    if ds is None:
        return 2
    eps = ds.episodes()
    if args.json:
        print(json.dumps([e.meta for e in eps], indent=2, ensure_ascii=False))
        return 0
    print(f"{len(eps)} episodes in {ds.root}")
    print(f"{'episode':<10} {'source':<12} {'task':<14} {'mode':<14} {'status':<11} "
          f"{'outcome':<9} {'end':<11}")
    for e in eps:
        m = e.meta
        print(f"{m['episode_id'][:8]:<10} {str(m.get('source_id'))[:12]:<12} "
              f"{str(m.get('task'))[:14]:<14} {str(m.get('mode')):<14} {e.status:<11} "
              f"{str(m.get('outcome')):<9} {str(m.get('end_reason')):<11}")
    return 0


def _has_hdf5(path: Path) -> bool:
    if path.is_file():
        return path.suffix.lower() in (".hdf5", ".h5")
    return path.is_dir() and any(p.suffix.lower() in (".hdf5", ".h5") for p in path.rglob("*"))


def _scan_other_formats(args: argparse.Namespace) -> int | None:
    """RLDS (TFDS folder) or HDF5 episode files; None when the path is neither."""
    path = Path(args.path)
    if (path / "robotdata.json").exists():
        return None
    desc = None
    if any(path.glob("**/dataset_info.json")) or (path / "dataset_info.json").exists():
        from robotdata_sdk.adapters.rlds import RLDSFormatError, RLDSSource
        try:
            desc = RLDSSource(path).describe()
        except RLDSFormatError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        header = (f"RLDS dataset {desc['name']} at {desc['root']}\n  splits: "
                  + ", ".join(f"{k} ({v} episodes)" for k, v in desc["splits"].items()))
        fields = desc["features"]
    elif _has_hdf5(path):
        from robotdata_sdk.adapters.hdf5 import describe_hdf5
        desc = describe_hdf5(path)
        header = (f"HDF5 episodes at {desc['root']}\n  {desc['files']} files, first: "
                  f"{desc['first_file']}, attrs: {desc['attrs']}")
        fields = desc["datasets"]
    if desc is None:
        return None
    if args.json:
        print(json.dumps(desc, indent=2, ensure_ascii=False, default=str))
        return 0
    print(header)
    print("  field map (field -> target):")
    for name, f in fields.items():
        print(f"    {name:<32} {str(f['dtype']):<8} {str(f['shape']):<14} -> {f['maps_to']}")
    unsupported = [n for n, f in fields.items() if f["maps_to"] == "unsupported"]
    if unsupported:
        print(f"  needs a decision: {', '.join(unsupported)} (map to 'ignore' to skip)")
    return 0


def cmd_verify(args: argparse.Namespace) -> int:
    ds = _open(args.path)
    if ds is None:
        return 2
    checks = ds.verify()
    counts: dict[str, int] = {}
    for c in checks:
        counts[c.status] = counts.get(c.status, 0) + 1
    if args.json:
        print(json.dumps({
            "summary": counts,
            "episodes": [{"episode_id": c.episode_id, "status": c.status, "rows": c.rows,
                          "seq_count": c.seq_count, "dropped": c.dropped,
                          "issues": [i.to_dict() for i in c.issues]} for c in checks],
        }, indent=2))
    else:
        summary = ", ".join(f"{v} {k}" for k, v in sorted(counts.items()))
        print(f"{len(checks)} episodes: {summary}")
        for c in checks:
            for i in c.issues:
                where = f" [{i.path}]" if i.path else ""
                print(f"  {c.episode_id[:8]} {c.status:<11} {i.code}: {i.message}{where}")
    bad = any(c.status in ("quarantined",) for c in checks)
    return 1 if bad else 0


def _load_map(path: str | None) -> dict[str, str] | None:
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def cmd_import(args: argparse.Namespace) -> int:
    from robotdata_sdk.schema import SchemaError

    common = {"source_id": args.source, "field_map": _load_map(args.map), "mode": args.mode,
              "action_source": args.action_source, "split": args.split}
    try:
        if args.format == "lerobot":
            from robotdata_sdk.adapters.lerobot import import_lerobot
            rep = import_lerobot(args.src, args.into, **common)
        elif args.format == "hdf5":
            from robotdata_sdk.adapters.hdf5 import import_hdf5
            rep = import_hdf5(args.src, args.into, fps=args.fps, task=args.task, **common)
        else:
            from robotdata_sdk.adapters.rlds import import_rlds
            rep = import_rlds(args.src, args.into, fps=args.fps, tfds_split=args.tfds_split,
                              last_step_action=args.last_step_action, **common)
    except (ValueError, SchemaError) as e:  # format errors subclass ValueError
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2, ensure_ascii=False))
    else:
        c = rep.counts
        print(f"imported {args.src} -> {args.into} as source {rep.source_id!r}")
        print(f"  ready {c['ready']}, duplicate {c['duplicate']}, "
              f"incomplete {c['incomplete']}, rejected {c['rejected']}, "
              f"excluded {c['excluded']}")
        for i in rep.issues:
            where = " ".join(f"{k}={v}" for k, v in (("path", i.path), ("field", i.field),
                                                      ("expected", i.expected)) if v)
            print(f"  episode {i.episode_index}: {i.code}: {i.message}  {where}")
            if i.fix:
                print(f"    fix: {i.fix}")
        for w in rep.warnings:
            print(f"  warning: episode {w.episode_index}: {w.code}: {w.message}")
        print(f"  report: imports/{rep.import_id}.json")
    return 1 if rep.errors else 0


def cmd_export(args: argparse.Namespace) -> int:
    from robotdata_sdk.adapters.lerobot import ExportError, export_lerobot

    try:
        rep = export_lerobot(args.archive, args.out, episode_ids=args.episode or None,
                             snapshot=args.snapshot, fps=args.fps,
                             robot_type=args.robot_type, overwrite=args.overwrite,
                             max_frame_age_ms=args.max_frame_age_ms)
    except ExportError as e:
        print(f"error [{e.code}]: {e}", file=sys.stderr)
        for ep in e.episodes:
            print(f"  {ep}", file=sys.stderr)
        return 2
    print(f"exported {len(rep.episodes)} episodes, {rep.total_frames} frames -> {args.out}")
    print("  read back and compared: frames, actions, observations, timestamps, cameras")
    if rep.dropped_final_observations:
        print(f"  {rep.dropped_final_observations} final observation rows without an action "
              "were left out (LeRobot needs an action on every frame)")
    for sk in rep.skipped:
        print(f"  skipped {sk['episode_id'][:8]}: {sk['reason']}")
    print("  id table: robotdata_export.json")
    return 0


def cmd_review(args: argparse.Namespace) -> int:
    ds = _open(args.path)
    if ds is None:
        return 2
    adm = ds.admissions()
    rows = [a for a in adm.values() if args.all or a.decision != "eligible"]
    if args.json:
        print(json.dumps([a.to_dict() for a in rows], indent=2, default=str))
        return 0
    counts: dict[str, int] = {}
    for a in adm.values():
        key = a.decision or a.file_state
        counts[key] = counts.get(key, 0) + 1
    print(f"{len(adm)} episodes: " + ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
    for a in rows:
        manual = f"  (manual: {a.manual['decision']} by {a.manual['author']})" if a.manual else ""
        print(f"  {a.episode_id[:8]} {a.file_state:<11} {str(a.decision):<9} {a.split:<10} "
              f"{','.join(a.reasons)}{manual}")
    return 0


def cmd_decide(args: argparse.Namespace) -> int:
    ds = _open(args.path)
    if ds is None:
        return 2
    match = [e.episode_id for e in ds.episodes() if e.episode_id.startswith(args.episode)]
    if len(match) != 1:
        print(f"error: {len(match)} episodes match {args.episode!r}", file=sys.stderr)
        return 2
    ds.decide(match[0], args.decision, args.reason)
    a = ds.admissions()[match[0]]
    print(f"{match[0][:8]}: now {a.decision} ({','.join(a.reasons)})")
    if a.manual and a.manual.get("ignored_because"):
        print(f"  the decision cannot override: {', '.join(a.manual['ignored_because'])}")
    return 0


def cmd_publish(args: argparse.Namespace) -> int:
    from robotdata_sdk.snapshots import PublishError, diff

    ds = _open(args.path)
    if ds is None:
        return 2
    before = ds.snapshot()
    try:
        res = ds.publish(reason=args.reason, schema_hash=args.schema)
    except PublishError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    snap = res.snapshot
    print(f"{res.message}: {snap.id}  " + ", ".join(f"{k} {v}"
                                                   for k, v in snap.manifest["counts"].items()))
    if res.created and before is not None:
        d = diff(before, snap)
        print(f"  vs {before.id}: +{len(d['added'])} / -{len(d['removed'])} episodes, "
              f"steps {d['steps']['before']} -> {d['steps']['after']}")
    for title, group in (("review", res.review), ("excluded", res.excluded),
                         ("not ready", res.not_ready)):
        if group:
            reasons: dict[str, int] = {}
            for rs in group.values():
                for r in rs:
                    reasons[r] = reasons.get(r, 0) + 1
            print(f"  {title}: {len(group)} (" + ", ".join(f"{k} {v}" for k, v in
                                                          sorted(reasons.items())) + ")")
    return 0


def cmd_snapshots(args: argparse.Namespace) -> int:
    from robotdata_sdk.snapshots import history

    ds = _open(args.path)
    if ds is None:
        return 2
    cur = ds.snapshot()
    for snap in ds.snapshots():
        mark = "*" if cur and snap.id == cur.id else " "
        counts = ", ".join(f"{k} {v}" for k, v in snap.manifest["counts"].items())
        print(f"{mark} {snap.id}  {snap.manifest['created_at'][:19]}  {counts}  "
              f"parent {snap.manifest['parent_id']}  {snap.manifest['reason']}")
    if args.history:
        for h in history(ds):
            print(f"  {h['at_utc'][:19]} {h['event']:<9} {h['snapshot_id']} by {h['author']}")
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    ds = _open(args.path)
    if ds is None:
        return 2
    print(json.dumps(ds.diff(args.a, args.b), indent=2))
    return 0


def cmd_revert(args: argparse.Namespace) -> int:
    from robotdata_sdk.snapshots import SnapshotUnavailable

    ds = _open(args.path)
    if ds is None:
        return 2
    try:
        snap = ds.revert(args.snapshot, args.reason)
    except SnapshotUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"latest is now {snap.id}")
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    """Send durable parts to a Team server (explicit opt-in; Community never needs it)."""
    import os
    import threading

    from robotdata_sdk.sync import SyncClient, SyncConflict

    key = os.environ.get(args.key_env) if args.key_env else None
    if args.key_file:
        key = Path(args.key_file).read_text().strip()
    if not key:
        print(f"error: no key (set ${args.key_env} or pass --key-file)", file=sys.stderr)
        return 2
    try:
        client = SyncClient(args.path, args.server, key, args.dataset, source=args.source,
                            allow_insecure=args.insecure)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    def show(rep) -> None:
        line = (f"sent {rep.parts_sent} parts, {len(rep.episodes_done)} episodes complete, "
                f"{len(rep.pending)} pending")
        if rep.conflicts:
            line += f", {len(rep.conflicts)} stopped on conflict: " + ", ".join(
                f"{k[:8]} {v}" for k, v in rep.conflicts.items())
        if rep.transient:
            line += f"; server unreachable ({rep.transient}), retry in {rep.retry_in_s:.0f} s"
        print(line, flush=True)

    try:
        if args.once:
            client.heartbeat()
            rep = client.run_once()
            show(rep)
            return 1 if rep.conflicts or rep.transient else 0
        stop = threading.Event()
        try:
            client.run(stop, on_report=show)
        except KeyboardInterrupt:
            stop.set()
        return 0
    except SyncConflict as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    finally:
        client.close()


def _server_key(args: argparse.Namespace) -> str | None:
    import os

    if args.key_file:
        return Path(args.key_file).read_text().strip() or None
    return os.environ.get(args.key_env)


def _no_key(args: argparse.Namespace) -> int:
    print(f"error: no key (set ${args.key_env} or pass --key-file)", file=sys.stderr)
    return 2


def cmd_pull(args: argparse.Namespace) -> int:
    """Copy a published version from a Team server into a local folder."""
    from robotdata_sdk import RunError, SnapshotUnavailable
    from robotdata_sdk.remote import RemoteDataset, ServerError
    from robotdata_sdk.sync import Transient

    key = _server_key(args)
    if not key:
        return _no_key(args)

    def show(done: int, total: int) -> None:
        end = "\n" if done == total else ""
        print(f"\r{done / 1e6:.1f} of {total / 1e6:.1f} MB", end=end, flush=True)

    try:
        ds = RemoteDataset(args.server, args.dataset, key, cache=args.path,
                           allow_insecure=args.insecure)
        snap = ds.pull(args.snapshot, progress=show)
        ds.check(snap)
        if args.prune:
            print(f"freed {ds.prune() / 1e6:.1f} MB")
    except (ValueError, ServerError, SnapshotUnavailable, RunError, Transient) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    counts = ", ".join(f"{k} {v}" for k, v in snap.manifest["counts"].items())
    print(f"{snap.id} is in {ds.root}: {counts}")
    return 0


def cmd_upload(args: argparse.Namespace) -> int:
    """Import a dataset folder or an archive into a Team server's dataset."""
    from robotdata_sdk.sync import Transient
    from robotdata_sdk.upload import ServerRefused, Uploader

    key = _server_key(args)
    if not key:
        return _no_key(args)

    def show(what: str, done: int, total: int) -> None:
        if not args.json:
            print(f"\r{what}: {done / 1e6:.1f} of {total / 1e6:.1f} MB", flush=True,
                  end="\n" if done == total else "")

    options = {"field_map": _load_map(args.map), "fps": args.fps, "task": args.task,
               "mode": args.mode, "action_source": args.action_source, "split": args.split,
               "source": args.source}
    try:
        up = Uploader(args.server, key, args.dataset, allow_insecure=args.insecure)
        upload = up.send(args.path, resume=args.resume, progress=show)
        found = up.scan(upload)
        if args.scan_only:
            print(json.dumps(found, indent=2, ensure_ascii=False))
            print(f"not imported; go on with: --resume {upload}", file=sys.stderr)
            return 0
        res = up.start(upload, {k: v for k, v in options.items() if v is not None})
    except (ValueError, FileNotFoundError, ServerRefused, Transient, TimeoutError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        c = res["counts"]
        print(", ".join(f"{k} {v}" for k, v in c.items()))
        for i in res["issues"]:
            print(f"  {i.get('path') or ''} episode {i.get('episode_index', '')}: "
                  f"{i['code']}: {i['message']}")
            if i.get("fix"):
                print(f"    fix: {i['fix']}")
    return 1 if any(res["counts"].get(k) for k in ("incomplete", "rejected")) else 0


def cmd_report(args: argparse.Namespace) -> int:
    """Send training reports that could not be delivered while the run was going on."""
    from robotdata_sdk.remote import RemoteDataset

    key = _server_key(args)
    if not key:
        return _no_key(args)
    try:
        ds = RemoteDataset.open_cache(args.path, key, allow_insecure=args.insecure)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    res = ds.send_reports(args.run, timeout=args.timeout)
    for name, state in res.items():
        print(f"{name}: {state}")
    if not res:
        print("no server runs in this folder")
    return 0 if all(v == "sent" for v in res.values()) else 1


def cmd_mcp(args: argparse.Namespace) -> int:
    """Started by an AI program: speaks MCP over stdin and stdout."""
    from robotdata_sdk.agent_server import serve

    root = Path(args.folder)
    if not root.is_dir():
        print(f"error: no folder {root}", file=sys.stderr)
        return 2
    if bool(args.server) != bool(args.dataset):
        print("error: --server and --dataset go together", file=sys.stderr)
        return 2
    try:
        serve(root, server=args.server, dataset=args.dataset, key_env=args.key_env)
    except ImportError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def cmd_todo(args: argparse.Namespace) -> int:
    print(f"robotdata {args.command}: not implemented yet (planned for a later milestone)",
          file=sys.stderr)
    return 2


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="robotdata", description="Robot learning data SDK")
    p.add_argument("--version", action="version", version=f"robotdata {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("doctor", help="check the environment")
    d.add_argument("path", nargs="?", help="folder to check free space for")
    d.set_defaults(func=cmd_doctor)

    s = sub.add_parser("scan", help="list episodes in an archive")
    s.add_argument("path")
    s.add_argument("--json", action="store_true")
    s.set_defaults(func=cmd_scan)

    v = sub.add_parser("verify", help="check hashes and completeness of an archive")
    v.add_argument("path")
    v.add_argument("--json", action="store_true")
    v.set_defaults(func=cmd_verify)

    i = sub.add_parser("import", help="import a dataset into an archive")
    i.add_argument("format", choices=["lerobot", "hdf5", "rlds"])
    i.add_argument("src", help="dataset folder")
    i.add_argument("--into", required=True, help="archive folder (created if needed)")
    i.add_argument("--source", help="source id (default: lerobot-<folder name>)")
    i.add_argument("--map", help="JSON field map {feature: target}")
    i.add_argument("--mode", default="demonstration")
    i.add_argument("--action-source", default="unknown",
                   choices=["policy", "human", "unknown"])
    i.add_argument("--split", default="train", choices=["train", "validation", "test"])
    i.add_argument("--fps", type=float, help="hdf5/rlds without timestamps: frame rate")
    i.add_argument("--task", help="hdf5: task name (default: folder name)")
    i.add_argument("--tfds-split", default="train", help="rlds: TFDS split to read")
    i.add_argument("--last-step-action", default="drop", choices=["drop", "keep"],
                   help="rlds: the last step's action is undefined in RLDS (default drop)")
    i.add_argument("--json", action="store_true")
    i.set_defaults(func=cmd_import)

    e = sub.add_parser("export", help="export archive episodes to another format")
    e.add_argument("format", choices=["lerobot"])
    e.add_argument("archive")
    e.add_argument("out", help="new folder to create")
    e.add_argument("--episode", action="append", help="episode id (repeatable; default all)")
    e.add_argument("--snapshot", help="export the train rows of a snapshot")
    e.add_argument("--fps", type=float, help="required for episodes not imported from LeRobot")
    e.add_argument("--robot-type")
    e.add_argument("--max-frame-age-ms", type=float,
                   help="oldest camera frame a step may get (default 50, or 1.5 frame periods)")
    e.add_argument("--overwrite", action="store_true")
    e.set_defaults(func=cmd_export)

    r = sub.add_parser("review", help="admission decisions and reasons")
    r.add_argument("path")
    r.add_argument("--all", action="store_true", help="also list eligible episodes")
    r.add_argument("--json", action="store_true")
    r.set_defaults(func=cmd_review)

    dc = sub.add_parser("decide", help="manual accept/reject of an episode")
    dc.add_argument("path")
    dc.add_argument("episode", help="episode id or unique prefix")
    dc.add_argument("decision", choices=["accept", "reject"])
    dc.add_argument("--reason", required=True)
    dc.set_defaults(func=cmd_decide)

    pb = sub.add_parser("publish", help="publish a snapshot of eligible episodes")
    pb.add_argument("path")
    pb.add_argument("--reason", default="manual publish")
    pb.add_argument("--schema", help="schema hash to publish (to switch schemas explicitly)")
    pb.set_defaults(func=cmd_publish)

    sn = sub.add_parser("snapshots", help="list snapshots")
    sn.add_argument("path")
    sn.add_argument("--history", action="store_true")
    sn.set_defaults(func=cmd_snapshots)

    df = sub.add_parser("diff", help="compare two snapshots")
    df.add_argument("path")
    df.add_argument("a")
    df.add_argument("b")
    df.set_defaults(func=cmd_diff)

    rv = sub.add_parser("revert", help="make an older snapshot latest again")
    rv.add_argument("path")
    rv.add_argument("snapshot")
    rv.add_argument("--reason", required=True)
    rv.set_defaults(func=cmd_revert)

    sy = sub.add_parser("sync", help="send durable parts to a Team server (opt-in)")
    sy.add_argument("path")
    sy.add_argument("--server", required=True, help="https://team.example.com")
    sy.add_argument("--dataset", required=True, help="server dataset id")
    sy.add_argument("--key-env", default="ROBOTDATA_KEY",
                    help="environment variable holding the source key (default ROBOTDATA_KEY)")
    sy.add_argument("--key-file", help="file holding the source key")
    sy.add_argument("--source", help="only episodes of this local source id")
    sy.add_argument("--once", action="store_true", help="one pass, then exit")
    sy.add_argument("--insecure", action="store_true", help="allow http:// to a remote host")
    sy.set_defaults(func=cmd_sync)

    pu = sub.add_parser("pull", help="copy a published version from a Team server")
    pu.add_argument("path", help="folder for the copy")
    pu.add_argument("--server", required=True, help="https://team.example.com")
    pu.add_argument("--dataset", required=True, help="server dataset id")
    pu.add_argument("--snapshot", help="version id (default: the current one)")
    pu.add_argument("--prune", action="store_true",
                    help="then delete episodes no readable version in the folder needs")
    pu.set_defaults(func=cmd_pull)

    ul = sub.add_parser("upload", help="import a dataset or an archive into a Team server")
    ul.add_argument("path", help="LeRobot, HDF5 or RLDS folder, a robotdata archive, or a .zip")
    ul.add_argument("--server", required=True, help="https://team.example.com")
    ul.add_argument("--dataset", required=True, help="server dataset id")
    ul.add_argument("--source", help="source name on the server (default: from the folder)")
    ul.add_argument("--map", help="JSON file: feature -> target")
    ul.add_argument("--fps", type=float, help="recording rate, if the files hold no time")
    ul.add_argument("--task")
    ul.add_argument("--mode", choices=["demonstration", "teleop", "train_rollout", "sim", "eval"])
    ul.add_argument("--action-source", choices=["human", "policy", "unknown"])
    ul.add_argument("--split", choices=["train", "validation", "test"])
    ul.add_argument("--scan-only", action="store_true", help="send and describe, do not import")
    ul.add_argument("--resume", metavar="UPLOAD", help="go on with an interrupted upload")
    ul.add_argument("--json", action="store_true")
    ul.set_defaults(func=cmd_upload)

    rp = sub.add_parser("report", help="send training reports left over from an outage")
    rp.add_argument("path", help="the cache folder")
    rp.add_argument("run", nargs="?", help="only this run")
    rp.add_argument("--timeout", type=float, default=600)
    rp.set_defaults(func=cmd_report)
    for x in (pu, ul, rp):
        x.add_argument("--key-env", default="ROBOTDATA_KEY",
                       help="environment variable holding the key (default ROBOTDATA_KEY)")
        x.add_argument("--key-file", help="file holding the key")
        x.add_argument("--insecure", action="store_true", help="allow http:// to a remote host")

    mc = sub.add_parser("mcp", help="let an AI program work with the archives in a folder")
    mc.add_argument("folder", help="the only folder the AI may touch")
    mc.add_argument("--server", help="Team server the AI may send to and copy from")
    mc.add_argument("--dataset", help="server dataset id")
    mc.add_argument("--key-env", default="ROBOTDATA_KEY",
                    help="environment variable holding the server key (default ROBOTDATA_KEY)")
    mc.set_defaults(func=cmd_mcp)

    for name in ("watch",):
        t = sub.add_parser(name, help="not implemented yet")
        t.add_argument("args", nargs="*")
        t.set_defaults(func=cmd_todo)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except BrokenPipeError:  # e.g. `robotdata scan runs | head`
        sys.stderr.close()
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
