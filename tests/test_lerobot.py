"""LeRobot v3 import/export (spec §10; acceptance C03, C04 parts).

The fixture was written by the real LeRobot 0.7.1 writer (fixtures/make_lerobot_fixture.py):
3 episodes in one shared data file, 2 cameras in shared MP4 files.
"""

import json
import shutil
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from robotdata_sdk import Dataset, Recorder, SchemaError
from robotdata_sdk.adapters.lerobot import (
    ExportError,
    LeRobotFormatError,
    LeRobotSource,
    export_lerobot,
    import_lerobot,
)
from robotdata_sdk.cli import main

FIXTURE = Path(__file__).parent.parent / "fixtures" / "lerobot_v3_tiny"
DATA = "data/chunk-000/file-000.parquet"


@pytest.fixture
def src(tmp_path):
    """A private copy of the fixture that a test may damage."""
    dst = tmp_path / "src"
    shutil.copytree(FIXTURE, dst)
    return dst


def rewrite_data(src: Path, fn) -> None:
    t = pq.read_table(src / DATA)
    pq.write_table(fn(t), src / DATA)


def test_fixture_shape_matches_c03_requirements():
    s = LeRobotSource(FIXTURE)
    eps = s.episodes
    assert len(eps) == 3
    assert len({(e["data/chunk_index"], e["data/file_index"]) for e in eps}) == 1  # shared
    assert s.video_keys == ["observation.images.top", "observation.images.wrist"]


def test_import_values_match_source(tmp_path):
    rep = import_lerobot(FIXTURE, tmp_path / "arc")
    assert rep.counts == {"ready": 3, "duplicate": 0, "incomplete": 0, "rejected": 0, "excluded": 0}
    raw = pq.read_table(FIXTURE / DATA).to_pydict()
    ds = Dataset.open(tmp_path / "arc")
    assert [c.status for c in ds.verify()] == ["ready"] * 3
    for ep in ds.episodes():
        idx = ep.meta["import"]["episode_index"]
        rows = [i for i, e in enumerate(raw["episode_index"]) if e == idx]
        t = ep.read().to_pydict()
        assert t["seq"] == [raw["frame_index"][i] for i in rows]
        np.testing.assert_array_equal(np.array(t["observation.state"], np.float32),
                                      np.array([raw["observation.state"][i] for i in rows],
                                               np.float32))
        np.testing.assert_array_equal(np.array(t["action_sent"], np.float32),
                                      np.array([raw["action"][i] for i in rows], np.float32))
        want_t = np.array([raw["timestamp"][i] for i in rows], np.float32)
        assert np.array_equal((np.array(t["t_ns"]) / 1e9).astype(np.float32), want_t)
        assert t["terminated"] == [raw["next.done"][i] for i in rows]
        assert t["is_last"][-1] and not any(t["is_last"][:-1])
    outcomes = [e.meta["outcome"] for e in ds.episodes()]
    assert outcomes == ["success", "failure", "success"]


def test_videos_referenced_in_place_with_ranges(tmp_path):
    import_lerobot(FIXTURE, tmp_path / "arc")
    eps = Dataset.open(tmp_path / "arc").episodes()
    ranges = []
    for ep in eps:
        streams = ep.manifest["streams"]
        assert [s["stream_id"] for s in streams] == ["observation.images.top",
                                                     "observation.images.wrist"]
        assert all(Path(s["uri"]).is_relative_to(FIXTURE.resolve()) for s in streams)
        ranges.append((streams[0]["from_s"], streams[0]["to_s"]))
    assert ranges == [(0.0, 1.2), (1.2, 2.1), (2.1, 3.6)]


def test_reimport_creates_no_duplicates(tmp_path):
    import_lerobot(FIXTURE, tmp_path / "arc")
    again = import_lerobot(FIXTURE, tmp_path / "arc")
    assert again.counts == {"ready": 0, "duplicate": 3, "incomplete": 0, "rejected": 0,
                            "excluded": 0}
    assert len(Dataset.open(tmp_path / "arc")) == 3


def test_moved_copy_is_still_a_duplicate(tmp_path, src):
    """Identity comes from content, not from the folder path or import time."""
    import_lerobot(FIXTURE, tmp_path / "arc", source_id="tiny")
    again = import_lerobot(src, tmp_path / "arc", source_id="tiny")
    assert again.counts["duplicate"] == 3


def test_new_meaning_creates_derived_revision(tmp_path):
    first = import_lerobot(FIXTURE, tmp_path / "arc")
    second = import_lerobot(FIXTURE, tmp_path / "arc", action_source="human")
    assert second.counts["ready"] == 3
    ds = Dataset.open(tmp_path / "arc")
    a, b = ds.episode(first.ready[0]), ds.episode(second.ready[0])
    assert a.meta["origin_id"] == b.meta["origin_id"]
    assert a.meta["revision"] != b.meta["revision"]


def test_defective_episodes_are_reported_and_good_ones_imported(tmp_path, src):
    def damage(t: pa.Table) -> pa.Table:
        d = t.to_pydict()
        keep = [i for i in range(t.num_rows)
                if not (d["episode_index"][i] == 1 and d["frame_index"][i] == 4)]
        t = t.take(keep)  # episode 1 lost a frame
        actions = t["action"].to_pylist()
        first_ep2 = t["episode_index"].to_pylist().index(2)
        actions[first_ep2 + 3][2] = float("nan")  # episode 2 has a NaN action
        return t.set_column(t.schema.get_field_index("action"), "action",
                            pa.array(actions, type=t.schema.field("action").type))

    rewrite_data(src, damage)
    rep = import_lerobot(src, tmp_path / "arc")
    assert rep.counts == {"ready": 1, "duplicate": 0, "incomplete": 1, "rejected": 1, "excluded": 0}
    by_ep = {i.episode_index: i for i in rep.issues}
    assert by_ep[1].code == "MISSING_PART" and by_ep[1].path == DATA and by_ep[1].fix
    assert by_ep[2].code == "BAD_VALUE" and by_ep[2].field == "action_sent"
    saved = json.loads((tmp_path / "arc" / "imports" / f"{rep.import_id}.json").read_text())
    assert saved["counts"] == rep.counts and len(saved["issues"]) == 2


def test_changed_video_quarantines_episode(tmp_path, src):
    rep = import_lerobot(src, tmp_path / "arc")
    video = src / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4"
    video.write_bytes(video.read_bytes() + b"\0")
    chk = Dataset.open(tmp_path / "arc").check_episode(rep.ready[0])
    assert chk.status == "quarantined"
    assert [i.code for i in chk.issues] == ["HASH_MISMATCH"]


def test_unsupported_feature_needs_explicit_decision(tmp_path, src):
    info = json.loads((src / "meta" / "info.json").read_text())
    info["features"]["observation.note"] = {"dtype": "string", "shape": [1], "names": None}
    (src / "meta" / "info.json").write_text(json.dumps(info))
    rewrite_data(src, lambda t: t.append_column("observation.note",
                                                pa.array(["x"] * t.num_rows)))
    with pytest.raises(SchemaError, match="observation.note"):
        import_lerobot(src, tmp_path / "arc", source_id="noted")
    rep = import_lerobot(src, tmp_path / "arc", source_id="noted",
                         field_map={"observation.note": "ignore"})
    assert rep.counts["ready"] == 3


def test_saved_field_map_is_reused_until_features_change(tmp_path, src):
    import_lerobot(src, tmp_path / "arc", source_id="tiny",
                   field_map={"next.reward": "ignore"})
    rep = import_lerobot(src, tmp_path / "arc", source_id="tiny")  # map reused
    assert rep.counts["duplicate"] == 3
    info = json.loads((src / "meta" / "info.json").read_text())
    info["features"]["action"]["shape"] = [7]
    (src / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(SchemaError, match="different features"):
        import_lerobot(src, tmp_path / "arc", source_id="tiny")


def test_paths_cannot_escape_dataset_folder(tmp_path, src):
    info = json.loads((src / "meta" / "info.json").read_text())
    info["data_path"] = "../../outside/file-{file_index:03d}.parquet"
    (src / "meta" / "info.json").write_text(json.dumps(info))
    rep = import_lerobot(src, tmp_path / "arc")
    assert rep.counts["rejected"] == 3
    assert {i.code for i in rep.issues} == {"BAD_PATH"}


def test_rejects_old_versions(tmp_path, src):
    info = json.loads((src / "meta" / "info.json").read_text())
    info["codebase_version"] = "v2.1"
    (src / "meta" / "info.json").write_text(json.dumps(info))
    with pytest.raises(LeRobotFormatError, match="v2.1"):
        LeRobotSource(src)


def test_export_round_trip_equals_source(tmp_path):
    import_lerobot(FIXTURE, tmp_path / "arc")
    rep = export_lerobot(tmp_path / "arc", tmp_path / "out")
    assert rep.total_frames == 36 and not rep.skipped
    out = tmp_path / "out"
    a = pq.read_table(FIXTURE / DATA)
    b = pq.read_table(out / DATA)
    for col in a.column_names:
        assert a[col].to_pylist() == b[col].to_pylist(), col
        assert a.schema.field(col).type == b.schema.field(col).type, col
    src_info = json.loads((FIXTURE / "meta" / "info.json").read_text())
    out_info = json.loads((out / "meta" / "info.json").read_text())
    assert out_info["features"] == src_info["features"]
    for key in ("fps", "total_episodes", "total_frames", "total_tasks", "robot_type"):
        assert out_info[key] == src_info[key], key
    for cam in ("observation.images.top", "observation.images.wrist"):
        rel = f"videos/{cam}/chunk-000/file-000.mp4"
        assert (out / rel).read_bytes() == (FIXTURE / rel).read_bytes()
    ids = json.loads((out / "robotdata_export.json").read_text())
    assert [e["episode_index"] for e in ids["episodes"]] == [0, 1, 2]
    assert (tmp_path / "arc").exists()  # source untouched


def test_export_gym_recording_drops_only_final_observation(tmp_path):
    gym = pytest.importorskip("gymnasium")
    with Recorder.local(tmp_path / "arc", source="sim") as rec:
        env = rec.wrap_gymnasium(gym.make("Pendulum-v1", max_episode_steps=10), task="swing",
                                 mode="sim")
        for s in range(2):
            env.reset(seed=s)
            while True:
                _, _, te, tr, _ = env.step(env.action_space.sample())
                if te or tr:
                    break
        env.close()
    with pytest.raises(ExportError, match="fps"):
        export_lerobot(tmp_path / "arc", tmp_path / "out")
    rep = export_lerobot(tmp_path / "arc", tmp_path / "out", fps=30)
    assert rep.dropped_final_observations == 2 and rep.total_frames == 20
    done = pq.read_table(tmp_path / "out" / DATA)["next.done"].to_pylist()
    assert done.count(True) == 2 and done[9] and done[19]


def test_export_refuses_existing_folder(tmp_path):
    import_lerobot(FIXTURE, tmp_path / "arc")
    (tmp_path / "out").mkdir()
    with pytest.raises(ExportError, match="exists"):
        export_lerobot(tmp_path / "arc", tmp_path / "out")


def test_cli_scan_import_export(tmp_path, capsys):
    assert main(["scan", str(FIXTURE)]) == 0
    out = capsys.readouterr().out
    assert "3 episodes" in out and "observation.images.wrist" in out and "#4" in out
    arc = str(tmp_path / "arc")
    assert main(["import", "lerobot", str(FIXTURE), "--into", arc]) == 0
    assert "ready 3" in capsys.readouterr().out
    assert main(["import", "lerobot", str(FIXTURE), "--into", arc]) == 0
    assert "duplicate 3" in capsys.readouterr().out
    assert main(["export", "lerobot", arc, str(tmp_path / "out")]) == 0
    assert "36 frames" in capsys.readouterr().out


def test_real_lerobot_reads_export(tmp_path):
    """Optional: open the export with LeRobot itself (runs where lerobot is installed)."""
    pytest.importorskip("lerobot")
    torch = pytest.importorskip("torch")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    import_lerobot(FIXTURE, tmp_path / "arc")
    export_lerobot(tmp_path / "arc", tmp_path / "out")
    ref = LeRobotDataset("robotdata/tiny_arm", root=FIXTURE)
    exp = LeRobotDataset("robotdata/tiny_arm_export", root=tmp_path / "out")
    assert (exp.num_episodes, exp.num_frames) == (ref.num_episodes, ref.num_frames)
    for i in range(len(ref)):
        r, e = ref[i], exp[i]
        for k, v in r.items():
            if isinstance(v, torch.Tensor):
                assert torch.equal(v, e[k]), (i, k)
            else:
                assert v == e[k], (i, k)
