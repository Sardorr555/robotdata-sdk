"""HDF5 episode files (spec §10, §18)."""

from pathlib import Path

import numpy as np
import pytest

from robotdata_sdk import Dataset, SchemaError
from robotdata_sdk.cli import main

h5py = pytest.importorskip("h5py")
from robotdata_sdk.adapters.hdf5 import HDF5FormatError, import_hdf5  # noqa: E402


def write_episode(path: Path, T: int, seed: int, *, timestamps: bool = True,
                  extra: dict | None = None) -> dict:
    rng = np.random.default_rng(seed)
    data = {
        "/observations/qpos": rng.normal(size=(T, 14)).astype(np.float32),
        "/observations/qvel": rng.normal(size=(T, 14)).astype(np.float32),
        "/observations/images/top": rng.integers(0, 255, (T, 12, 16, 3), dtype=np.uint8),
        "/observations/images/wrist": rng.integers(0, 255, (T, 12, 16, 3), dtype=np.uint8),
        "/action": rng.normal(size=(T, 14)).astype(np.float32),
    }
    if timestamps:
        data["/timestamps"] = (1000.0 + np.arange(T) * 0.02).astype(np.float64)
    data.update(extra or {})
    with h5py.File(path, "w") as f:
        f.attrs["sim"] = True
        for k, v in data.items():
            f[k] = v
    return data


def make_dir(tmp_path: Path, n: int = 3, **kw) -> tuple[Path, list[dict]]:
    d = tmp_path / "aloha_transfer_cube"
    d.mkdir()
    return d, [write_episode(d / f"episode_{i}.hdf5", 20 + i, i, **kw) for i in range(n)]


def test_import_values_and_cameras_in_place(tmp_path):
    src, data = make_dir(tmp_path)
    rep = import_hdf5(src, tmp_path / "arc")
    assert rep.counts["ready"] == 3 and not rep.issues
    ds = Dataset.open(tmp_path / "arc")
    assert [c.status for c in ds.verify()] == ["ready"] * 3
    for ep, d in zip(ds.episodes(), data, strict=True):
        t = ep.read().to_pydict()
        np.testing.assert_array_equal(np.array(t["observation.state"], np.float32),
                                      d["/observations/qpos"])
        np.testing.assert_array_equal(np.array(t["observation.qvel"], np.float32),
                                      d["/observations/qvel"])
        np.testing.assert_array_equal(np.array(t["action_sent"], np.float32), d["/action"])
        # time is relative to the episode start, taken from /timestamps (20 ms steps)
        assert t["t_ns"][:3] == [0, 20_000_000, 40_000_000]
        cams = {s["stream_id"]: s for s in ep.manifest["streams"]}
        assert set(cams) == {"top", "wrist"}
        assert cams["top"]["hdf5_path"] == "/observations/images/top"
        assert cams["top"]["kind"] == "hdf5_images" and cams["top"]["frames"] == len(t["seq"])
        assert ep.meta["task"] == "aloha_transfer_cube"


def test_natural_file_order(tmp_path):
    d = tmp_path / "eps"
    d.mkdir()
    for i in (10, 2, 1):
        write_episode(d / f"episode_{i}.hdf5", 5, i)
    rep = import_hdf5(d, tmp_path / "arc")
    eps = Dataset.open(tmp_path / "arc").episodes()
    assert [e.meta["import"]["file"] for e in eps] == ["episode_1.hdf5", "episode_2.hdf5",
                                                       "episode_10.hdf5"]
    assert rep.counts["ready"] == 3


def test_time_is_never_guessed(tmp_path):
    src, _ = make_dir(tmp_path, timestamps=False)
    with pytest.raises(HDF5FormatError, match="fps"):
        import_hdf5(src, tmp_path / "arc")
    rep = import_hdf5(src, tmp_path / "arc", fps=50)
    ep = Dataset.open(tmp_path / "arc").episodes()[0]
    assert rep.counts["ready"] == 3 and ep.read()["t_ns"].to_pylist()[:2] == [0, 20_000_000]
    assert ep.meta["clock_id"] == "fixed-fps"


def test_reimport_is_idempotent(tmp_path):
    src, _ = make_dir(tmp_path)
    import_hdf5(src, tmp_path / "arc")
    rep = import_hdf5(src, tmp_path / "arc")
    assert rep.counts["duplicate"] == 3 and len(Dataset.open(tmp_path / "arc")) == 3


def test_defective_files(tmp_path):
    src, _ = make_dir(tmp_path, n=2)
    # cut short: images have fewer frames than the action
    with h5py.File(src / "episode_2.hdf5", "w") as f:
        f["/observations/qpos"] = np.zeros((10, 14), np.float32)
        f["/observations/qvel"] = np.zeros((10, 14), np.float32)
        f["/observations/images/top"] = np.zeros((7, 12, 16, 3), np.uint8)
        f["/observations/images/wrist"] = np.zeros((10, 12, 16, 3), np.uint8)
        f["/action"] = np.zeros((10, 14), np.float32)
        f["/timestamps"] = np.arange(10) * 0.02
    (src / "episode_3.hdf5").write_bytes(b"not an hdf5 file")
    bad = write_episode(src / "episode_4.hdf5", 6, 4)
    with h5py.File(src / "episode_4.hdf5", "r+") as f:
        a = bad["/action"].copy()
        a[2, 5] = np.inf
        f["/action"][...] = a
    rep = import_hdf5(src, tmp_path / "arc")
    assert rep.counts == {"ready": 2, "duplicate": 0, "incomplete": 1, "rejected": 2,
                          "excluded": 0}
    by_path = {i.path: i for i in rep.issues}
    assert by_path["episode_2.hdf5"].code == "MISSING_PART"
    assert by_path["episode_2.hdf5"].field == "/observations/images/top"
    assert by_path["episode_3.hdf5"].code == "DECODE_FAILED"
    assert by_path["episode_4.hdf5"].code == "BAD_VALUE"
    assert by_path["episode_4.hdf5"].field == "/action"


def test_external_links_are_refused(tmp_path):
    src, _ = make_dir(tmp_path, n=1)
    other = tmp_path / "secret.hdf5"
    with h5py.File(other, "w") as f:
        f["data"] = np.zeros((20, 14), np.float32)
    write_episode(src / "episode_1.hdf5", 20, 1)
    with h5py.File(src / "episode_1.hdf5", "r+") as f:
        f["/observations/leak"] = h5py.ExternalLink(str(other), "/data")
    rep = import_hdf5(src, tmp_path / "arc")
    issue = next(i for i in rep.issues if i.path == "episode_1.hdf5")
    assert issue.code == "UNSAFE_FILE" and "external link" in issue.message
    assert rep.counts["ready"] == 1


def test_unknown_dataset_needs_decision(tmp_path):
    src, _ = make_dir(tmp_path, extra={"/base_action": np.zeros((20, 2), np.float32)}, n=1)
    with pytest.raises(SchemaError, match="/base_action"):
        import_hdf5(src, tmp_path / "arc")
    rep = import_hdf5(src, tmp_path / "arc", field_map={"/base_action": "observation:base"})
    ep = Dataset.open(tmp_path / "arc").episode(rep.ready[0])
    assert "observation.base" in ep.read().column_names


def test_changed_file_is_quarantined(tmp_path):
    src, _ = make_dir(tmp_path, n=1)
    rep = import_hdf5(src, tmp_path / "arc")
    with h5py.File(src / "episode_0.hdf5", "r+") as f:
        f.attrs["edited"] = 1
    assert Dataset.open(tmp_path / "arc").check_episode(rep.ready[0]).status == "quarantined"


def test_cli(tmp_path, capsys):
    src, _ = make_dir(tmp_path, n=2)
    assert main(["scan", str(src)]) == 0
    out = capsys.readouterr().out
    assert "camera:top" in out and "observation:state" in out
    assert main(["import", "hdf5", str(src), "--into", str(tmp_path / "arc")]) == 0
    assert "ready 2" in capsys.readouterr().out
