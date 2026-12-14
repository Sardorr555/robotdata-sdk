"""Command line interface (spec §13): doctor, scan, verify. watch, sync, export: next stages."""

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

    for name in ("watch", "sync", "export"):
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
