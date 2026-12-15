"""C01 (spec §21): works with the network switched off; the archive moves between machines."""

import socket
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "c01_offline.py"


def test_c01_script_without_network(tmp_path):
    proc = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "work")],
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert '"problems": []' in proc.stdout


def test_core_never_opens_sockets(tmp_path, monkeypatch):
    """Record, verify, publish and read with every socket call failing."""
    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    from robotdata_sdk.cli import main
    from tests.test_m2 import record

    record(tmp_path, n=3, steps=4)
    assert main(["verify", str(tmp_path)]) == 0
    assert main(["publish", str(tmp_path)]) == 0
    assert main(["doctor", str(tmp_path)]) in (0, 1)
