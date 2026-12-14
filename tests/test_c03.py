"""Acceptance C03 (spec §21): two good and one defective episode in each of LeRobot, HDF5 and
RLDS, imported into one archive, then imported again.

Expected: six ready, three errors with path and reason, no duplicates; the two LeRobot
attempts that share one data file are separated; the good LeRobot attempts export to v3 and
read back equal.
"""

import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from robotdata_sdk import Dataset
from robotdata_sdk.adapters.lerobot import LeRobotSource, export_lerobot, import_lerobot

h5py = pytest.importorskip("h5py")
pytest.importorskip("tensorflow_datasets")
from robotdata_sdk.adapters.hdf5 import import_hdf5  # noqa: E402
from robotdata_sdk.adapters.rlds import import_rlds  # noqa: E402

FIX = Path(__file__).parent.parent / "fixtures"


def lerobot_two_good_one_broken(dst: Path) -> Path:
    shutil.copytree(FIX / "lerobot_v3_tiny", dst)
    data = dst / "data" / "chunk-000" / "file-000.parquet"
    t = pq.read_table(data)
    ep, fi = t["episode_index"].to_pylist(), t["frame_index"].to_pylist()
    pq.write_table(t.take([i for i in range(t.num_rows) if not (ep[i] == 2 and fi[i] == 7)]),
                   data)
    return dst


def hdf5_two_good_one_broken(dst: Path) -> Path:
    dst.mkdir()
    rng = np.random.default_rng(0)
    for i, (T, cut) in enumerate([(15, False), (18, False), (16, True)]):
        with h5py.File(dst / f"episode_{i}.hdf5", "w") as f:
            f["/observations/qpos"] = rng.normal(size=(T, 6)).astype(np.float32)
            f["/observations/images/top"] = np.zeros((T - 4 if cut else T, 8, 8, 3), np.uint8)
            f["/action"] = rng.normal(size=(T, 6)).astype(np.float32)
            f["/timestamps"] = np.arange(T) / 30.0
    return dst


def run_all(tmp: Path, arc: Path):
    return [
        import_lerobot(tmp / "lerobot", arc),
        import_hdf5(tmp / "hdf5", arc),
        import_rlds(FIX / "rlds_tiny", arc, fps=10,
                    field_map={"observation/image": "ignore"}),
    ]


def test_c03(tmp_path):
    lerobot_two_good_one_broken(tmp_path / "lerobot")
    hdf5_two_good_one_broken(tmp_path / "hdf5")
    arc = tmp_path / "arc"

    first = run_all(tmp_path, arc)
    assert sum(r.counts["ready"] for r in first) == 6
    errors = [i for r in first for i in r.issues]
    assert len(errors) == 3
    assert all(i.path and i.code and i.message for i in errors)
    assert {i.code for i in errors} == {"MISSING_PART", "SOURCE_INVALID"}

    # the two LeRobot attempts from the shared data file are separate episodes
    src = LeRobotSource(tmp_path / "lerobot")
    shared = [e for e in src.episodes if (e["data/chunk_index"], e["data/file_index"]) == (0, 0)]
    assert len(shared) == 3
    ds = Dataset.open(arc)
    le = [e for e in ds.episodes() if e.meta["import"]["format"] == "lerobot"]
    assert [e.read().num_rows for e in le] == [12, 9]

    second = run_all(tmp_path, arc)
    assert sum(r.counts["ready"] for r in second) == 0
    assert sum(r.counts["duplicate"] for r in second) == 7  # 6 ready + 1 kept invalid
    assert len(Dataset.open(arc)) == 7  # nothing duplicated
    admitted = [e for e in Dataset.open(arc).episodes()
                if (e.meta.get("admission") or {}).get("status") != "excluded"]
    assert len(admitted) == 6

    # control export of the good LeRobot attempts (standard reader check: test_lerobot.py)
    rep = export_lerobot(arc, tmp_path / "out", episode_ids=[e.episode_id for e in le])
    assert rep.total_frames == 21 and len(rep.episodes) == 2
