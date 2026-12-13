"""Command line interface: doctor, scan, watch, verify, sync, export (spec §13)."""

import argparse
import sys

from robotdata_sdk import __version__

COMMANDS = ("doctor", "scan", "watch", "verify", "sync", "export")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="robotdata")
    parser.add_argument("--version", action="version", version=f"robotdata {__version__}")
    parser.add_argument("command", choices=COMMANDS)
    args = parser.parse_args(argv)
    print(f"robotdata {args.command}: not implemented yet", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
