import json

from robotdata_sdk import Dataset
from robotdata_sdk.cli import main
from tests.test_recorder import record


def test_doctor_runs(capsys):
    assert main(["doctor"]) in (0, 1)
    assert "robotdata-sdk" in capsys.readouterr().out


def test_scan_and_verify(tmp_path, arm_schema, capsys):
    record(tmp_path, arm_schema, n_episodes=2, steps=10)
    assert main(["scan", str(tmp_path)]) == 0
    assert "2 episodes" in capsys.readouterr().out
    assert main(["verify", str(tmp_path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["summary"] == {"ready": 2}


def test_verify_flags_tampering(tmp_path, arm_schema, capsys):
    record(tmp_path, arm_schema, n_episodes=1, steps=10)
    ep = Dataset.open(tmp_path).episodes()[0]
    (tmp_path / ep.manifest["parts"][0]["path"]).write_bytes(b"garbage")
    assert main(["verify", str(tmp_path)]) == 1
    assert "HASH_MISMATCH" in capsys.readouterr().out


def test_not_an_archive(tmp_path, capsys):
    assert main(["verify", str(tmp_path)]) == 2
