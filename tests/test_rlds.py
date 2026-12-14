"""RLDS via TFDS (spec §10). Runs where tensorflow-datasets is installed (CI job "rlds").

The fixture was written by TFDS (fixtures/make_rlds_fixture.py): episode ep0 ends terminal,
ep1 is cut by a time limit, ep2 is flagged invalid.
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from robotdata_sdk import Dataset, SchemaError
from robotdata_sdk.cli import main

pytest.importorskip("tensorflow_datasets")
from robotdata_sdk.adapters.rlds import RLDSFormatError, RLDSSource, import_rlds  # noqa: E402

FIXTURE = Path(__file__).parent.parent / "fixtures" / "rlds_tiny"
IGNORE_IMAGES = {"observation/image": "ignore"}


def by_file(ds):
    return {e.meta["extra"]["episode_metadata"]["file_path"]: e for e in ds.episodes()}


def test_finds_dataset_and_structure():
    s = RLDSSource(FIXTURE)
    assert s.root.name == "1.0.0"
    fmap = {k: v["maps_to"] for k, v in s.describe()["features"].items()}
    assert fmap["observation/image"] == "unsupported"  # needs an explicit decision
    assert fmap["episode_metadata/file_path"] == "origin"


def test_needs_fps_and_image_decision(tmp_path):
    with pytest.raises(SchemaError, match="observation/image"):
        import_rlds(FIXTURE, tmp_path / "arc", fps=10)
    with pytest.raises(RLDSFormatError, match="fps"):
        import_rlds(FIXTURE, tmp_path / "arc", field_map=IGNORE_IMAGES)


def test_import_semantics(tmp_path):
    rep = import_rlds(FIXTURE, tmp_path / "arc", fps=10, field_map=IGNORE_IMAGES)
    assert rep.counts == {"ready": 2, "duplicate": 0, "incomplete": 0, "rejected": 0,
                          "excluded": 1}
    assert [i.code for i in rep.issues] == ["SOURCE_INVALID"]
    eps = by_file(Dataset.open(tmp_path / "arc"))
    reached, cut, invalid = eps["ep0.npz"], eps["ep1.npz"], eps["ep2.npz"]

    t = reached.read().to_pydict()
    assert len(t["seq"]) == 6
    assert t["action_sent"][-1] is None and t["reward"][-1] is None  # no invented action
    assert all(a is not None for a in t["action_sent"][:-1])
    assert t["terminated"][-2:] == [True, True] and not any(t["truncated"])
    assert reached.meta["end_reason"] == "terminated"
    assert reached.meta["task"] == "reach the red goal"
    assert t["t_ns"][:3] == [0, 100_000_000, 200_000_000]

    c = cut.read().to_pydict()
    assert c["truncated"][-2:] == [True, True] and not any(c["terminated"])
    assert cut.meta["end_reason"] == "truncated"

    assert invalid.meta["admission"] == {"status": "excluded", "reason": "SOURCE_INVALID"}
    assert reached.meta.get("admission") is None
    assert reached.meta["origin_id"] == "rlds:tiny_rlds:ep0.npz"  # original id kept


def test_values_match_tfds(tmp_path):
    import tensorflow_datasets as tfds

    import_rlds(FIXTURE, tmp_path / "arc", fps=10, field_map=IGNORE_IMAGES)
    eps = by_file(Dataset.open(tmp_path / "arc"))
    b = tfds.builder_from_directory(str(FIXTURE / "tiny_rlds" / "1.0.0"))
    for ep in tfds.as_numpy(b.as_dataset(split="train", shuffle_files=False)):
        steps = list(ep["steps"])
        t = eps[ep["episode_metadata"]["file_path"].decode()].read().to_pydict()
        np.testing.assert_array_equal(np.array(t["observation.state"], np.float32),
                                      np.stack([s["observation"]["state"] for s in steps]))
        np.testing.assert_array_equal(np.array(t["action_sent"][:-1], np.float32),
                                      np.stack([s["action"] for s in steps[:-1]]))


def test_keep_last_action_is_a_new_revision(tmp_path):
    a = import_rlds(FIXTURE, tmp_path / "arc", fps=10, field_map=IGNORE_IMAGES)
    b = import_rlds(FIXTURE, tmp_path / "arc", fps=10, field_map=IGNORE_IMAGES,
                    last_step_action="keep")
    assert b.counts["ready"] == 2 and b.counts["excluded"] == 1
    ds = Dataset.open(tmp_path / "arc")
    old, new = ds.episode(a.ready[0]), ds.episode(b.ready[0])
    assert old.meta["origin_id"] == new.meta["origin_id"]
    assert new.read()["action_sent"].to_pylist()[-1] is not None


def test_reimport_no_duplicates(tmp_path):
    import_rlds(FIXTURE, tmp_path / "arc", fps=10, field_map=IGNORE_IMAGES)
    rep = import_rlds(FIXTURE, tmp_path / "arc", fps=10)  # saved map reused
    assert rep.counts["duplicate"] == 3 and len(Dataset.open(tmp_path / "arc")) == 3


def test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes(tmp_path):
    import json
    rep = import_rlds(FIXTURE, tmp_path / "arc", fps=10, field_map=IGNORE_IMAGES)
    rec = json.loads((tmp_path / "arc" / "imports" / f"{rep.import_id}.json").read_text())
    assert any(k.endswith(".tfrecord-00000-of-00001") for k in rec["file_sha256"])
    assert rec["dataset"] == "tiny_rlds:1.0.0"


def test_not_rlds(tmp_path):
    shutil.copytree(FIXTURE, tmp_path / "copy")
    (tmp_path / "copy" / "tiny_rlds" / "1.0.0" / "features.json").write_text("{}")
    with pytest.raises(RLDSFormatError):
        RLDSSource(tmp_path / "copy")


def test_export_skips_excluded(tmp_path):
    from robotdata_sdk.adapters.lerobot import export_lerobot

    import_rlds(FIXTURE, tmp_path / "arc", fps=10, field_map=IGNORE_IMAGES)
    rep = export_lerobot(tmp_path / "arc", tmp_path / "out")
    assert len(rep.episodes) == 2
    assert [s["reason"] for s in rep.skipped] == ["SOURCE_INVALID"]
    assert rep.dropped_final_observations == 2


def test_cli(tmp_path, capsys):
    assert main(["scan", str(FIXTURE)]) == 0
    assert "tiny_rlds:1.0.0" in capsys.readouterr().out
    import json
    m = tmp_path / "map.json"
    m.write_text(json.dumps(IGNORE_IMAGES))
    code = main(["import", "rlds", str(FIXTURE), "--into", str(tmp_path / "arc"), "--fps", "10",
                 "--map", str(m)])
    out = capsys.readouterr().out
    assert code == 1  # one episode excluded is reported as an error
    assert "ready 2" in out and "excluded 1" in out and "SOURCE_INVALID" in out
