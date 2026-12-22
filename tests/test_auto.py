"""Automatic boundaries and storage quota (spec §07, §09; acceptance C08 parts)."""

import numpy as np
import pytest

from robotdata_sdk import Dataset, Recorder, SourceSchema
from robotdata_sdk.auto import MotionProfile, SegmentProfile

JOINT = SourceSchema.from_dict({
    "name": "joint-v1",
    "observation": {"state": {"dtype": "float64", "shape": [2], "unit": "rad"}},
    "action": {"dtype": "float64", "shape": [2], "unit": "rad"},
})
HZ = 100
DT = 1_000_000_000 // HZ


def stream(plan, seed=0, jitter=2e-5):
    """plan: [(seconds, rad/s), ...] -> list of (t_ns, step). Joint 0 moves, joint 1 jitters."""
    rng = np.random.default_rng(seed)
    q = np.zeros(2)
    t = 0
    out = []
    for seconds, speed in plan:
        for _ in range(int(seconds * HZ)):
            q = q + np.array([speed / HZ, 0.0]) + rng.uniform(-jitter, jitter, 2)
            out.append((t, {"observation": q.copy(), "action_sent": q.copy(),
                            "action_source": "human"}))
            t += DT
    return out


def run(tmp_path, plan, profile=None, **kw):
    with Recorder.local(tmp_path, source="arm", schema=JOINT) as rec:
        auto = rec.attach(profile, task="wipe", **kw)
        for t, s in stream(plan):
            auto.sample(s, t)
        auto.close()
    return auto.episode_ids


def test_jitter_below_threshold_starts_nothing(tmp_path):
    assert run(tmp_path, [(10, 0.0)]) == []


def test_short_pause_one_attempt_long_pause_two(tmp_path):
    ids = run(tmp_path, [(2, 0.0), (2, 0.5), (1, 0.0), (2, 0.5), (4, 0.0), (2, 0.5), (4, 0.0)])
    assert len(ids) == 2  # the 1 s pause stays inside, the 4 s pause splits
    ds = Dataset.open(tmp_path)
    first, second = (ds.episode(i) for i in ids)
    t1 = first.read()["t_ns"].to_pylist()
    # 1 s pre-roll + 2 s + 1 s + 2 s of motion + 3 s still before the stop is confirmed
    assert abs(t1[-1] / 1e9 - 9.0) < 0.05
    assert first.meta["end_reason"] == "motion_stopped" and first.meta["outcome"] == "unknown"
    assert second.meta["end_reason"] == "motion_stopped"
    assert first.meta["extra"]["auto_boundary"]["profile"]["start_threshold"] == 0.05
    # the pre-roll starts 1 s before motion onset
    q = np.array(first.read()["observation.state"].to_pylist())
    onset = int(np.argmax(np.abs(np.diff(q[:, 0])) * HZ > 0.05))
    assert abs(onset / HZ - 1.0) < 0.05


def test_brief_twitch_is_not_a_start(tmp_path):
    assert run(tmp_path, [(2, 0.0), (0.1, 0.5), (3, 0.0)]) == []  # 100 ms < 200 ms hold


def test_stream_end_is_visible(tmp_path):
    ids = run(tmp_path, [(1, 0.0), (2, 0.5)])
    assert Dataset.open(tmp_path).episode(ids[0]).meta["end_reason"] == "stream_closed"


def test_velocity_field_and_calibration(tmp_path):
    schema = SourceSchema.from_dict({
        "name": "joint-vel", "observation": {
            "state": {"dtype": "float64", "shape": [1]},
            "velocity": {"dtype": "float64", "shape": [1], "unit": "rad/s"}},
        "action": {"dtype": "float64", "shape": [1]}})
    prof = MotionProfile(start_threshold=1.0, stop_threshold=0.5, stop_hold_s=1.0,
                         velocity_key="velocity")
    with Recorder.local(tmp_path, source="arm", schema=schema) as rec:
        auto = rec.attach(prof, task="t")
        for i in range(600):
            w = 2.0 if 100 <= i < 300 else 0.6  # 0.6 rad/s: above stop, below start
            auto.sample({"observation": {"state": [0.0], "velocity": [w]},
                         "action_sent": [0.0]}, i * DT)
        auto.close()
    assert len(auto.episode_ids) == 1  # 0.6 rad/s neither starts nor stops an episode
    assert Dataset.open(tmp_path).episode(auto.episode_ids[0]).meta["end_reason"] == \
        "stream_closed"


def test_segments_share_session_and_stay_in_review(tmp_path):
    ids = run(tmp_path, [(130, 0.0)], profile=SegmentProfile(seconds=60))
    ds = Dataset.open(tmp_path)
    eps = [ds.episode(i) for i in ids]
    assert len(eps) == 3 and len({e.meta["session_id"] for e in eps}) == 1
    assert len({e.meta["origin_id"] for e in eps}) == 1  # one group -> one split
    assert [e.meta["end_reason"] for e in eps] == ["segment", "segment", "stream_closed"]
    adm = ds.admissions()
    assert adm[ids[0]].decision == "review" and adm[ids[0]].reasons == ["TECHNICAL_SEGMENT"]


def fake_disk(monkeypatch, total, used, free):
    from collections import namedtuple

    import robotdata_sdk.recorder as r
    usage = namedtuple("usage", "total used free")(total, used, free)
    monkeypatch.setattr(r.shutil, "disk_usage", lambda _: usage)


def test_reserved_space_is_not_counted_as_used(tmp_path, monkeypatch):
    fake_disk(monkeypatch, total=1000, used=90, free=10)  # 900 reserved: really 90 % full
    with Recorder.local(tmp_path / "a", source="arm", schema=JOINT) as rec:
        assert rec._storage_level() == pytest.approx(0.9)
    fake_disk(monkeypatch, total=1000, used=20, free=30)  # 5 % of the volume is free, 60 % of ours
    with Recorder.local(tmp_path / "b", source="arm", schema=JOINT) as rec:
        assert rec._storage_level() == pytest.approx(0.4)


def test_quota_warns_stops_records_loss_and_resumes(tmp_path, monkeypatch):
    fake_disk(monkeypatch, total=1000, used=100, free=900)  # not this machine's disk
    rec = Recorder.local(tmp_path, source="arm", schema=JOINT, quota_bytes=10**9)
    rec.start_episode("wipe", mode="demonstration")
    steps = stream([(3, 0.5)])
    for t, s in steps[:100]:
        assert rec.try_log(s, t_ns=t) == "accepted"
    rec.flush()
    used = rec.quota_status()["archive_bytes"]
    rec.quota_bytes = int(used / 0.85)        # now 85 % full
    rec._level_at = -1
    with pytest.warns(ResourceWarning, match="QUOTA_WARNING"):
        assert rec.try_log(steps[100][1], t_ns=steps[100][0]) == "accepted"
    rec.quota_bytes = int(used / 0.97)        # 97 % full: stop taking frames
    rec._level_at = -1
    with pytest.warns(ResourceWarning, match="QUOTA_EXCEEDED"):
        results = [rec.try_log(s, t_ns=t) for t, s in steps[101:150]]
    assert set(results) == {"dropped"} and not rec.status().accepting
    first = rec.status().open_episode
    rec.quota_bytes = used * 10               # space freed
    rec._level_at = -1
    assert rec.try_log(steps[150][1], t_ns=steps[150][0]) == "accepted"
    second = rec.status().open_episode
    assert second != first                    # a new episode after the loss
    for t, s in steps[151:]:
        rec.try_log(s, t_ns=t)
    rec.end_episode()
    rec.close()
    ds = Dataset.open(tmp_path)
    a, b = ds.episode(first), ds.episode(second)
    assert a.meta["end_reason"] == "quota_exceeded"
    loss = a.meta["loss_intervals"][0]
    assert loss["reason"] == "QUOTA_EXCEEDED" and loss["dropped"] == 49
    assert loss["from_ns"] == steps[101][0] and loss["to_ns"] == steps[150][0]
    assert ds.check_episode(first).status == "ready"  # 101 stored + 49 dropped = 150 seq
    tb = b.read()["t_ns"].to_pylist()
    assert tb[0] == 0 and tb[1] == DT          # the new episode has its own clock
