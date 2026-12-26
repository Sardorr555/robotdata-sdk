"""Cameras: recording next to the steps, time, losses, reading, training, export (spec §08)."""

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

pytest.importorskip("av")

import av  # noqa: E402

from robotdata_sdk import Camera, Dataset, FieldSpec, Recorder, Rule, SchemaError, SourceSchema
from robotdata_sdk.adapters.hdf5 import import_hdf5  # noqa: E402
from robotdata_sdk.adapters.lerobot import (  # noqa: E402
    ExportError,
    export_lerobot,
    import_lerobot,
)
from robotdata_sdk.auto import MotionProfile  # noqa: E402
from robotdata_sdk.video import contact_sheet, write_episode_video  # noqa: E402

SCHEMA = SourceSchema("arm", {"state": FieldSpec("float32", (2,))}, FieldSpec("float32", (2,)))
H, W, MS = 64, 96, 1_000_000


def image(k, h=H, w=W):
    """Frame number k as a 7-bit pattern of 12-pixel bars: survives compression."""
    a = np.zeros((h, w, 3), np.uint8)
    for b in range(7):
        a[:, b * 12:(b + 1) * 12] = 230 if k >> b & 1 else 20
    return a


def number(a):
    return sum(1 << b for b in range(7) if a[8:-8, b * 12 + 4:b * 12 + 8].mean() > 125)


def step(i):
    return {"observation": np.array([i, -i], np.float32), "action_sent": np.ones(2, np.float32),
            "action_source": "human"}


def record(root, seconds=1.0, lost=(), cams=("top",), camera=None, offset=0, ep_id=None, rate=30,
           **kw):
    """100 Hz steps and `rate` frames a second; frames in `lost` never reach the encoder."""
    with Recorder.local(root, "arm-01", SCHEMA,
                        cameras={c: camera or Camera(max_queue=1000) for c in cams}, **kw) as rec:
        ep = rec.start_episode("pick", mode="demonstration", episode_id=ep_id)
        for i in range(int(seconds * 100)):
            rec.try_log(step(i), t_ns=i * 10 * MS)
        for c in cams:
            w = rec._cams[c]
            for k in range(int(seconds * rate)):
                full, w.cam = w.cam, (Camera(max_queue=0) if k in lost else w.cam)
                r = rec.try_log_frame(c, image(k), t_ns=round(k * 1e9 / rate) + offset)
                w.cam = full
                assert r == ("dropped" if k in lost else "accepted")
        rec.end_episode("success")
    assert rec.status().errors == []
    return ep


def test_frames_come_back_at_their_exact_times(tmp_path):
    ep = record(tmp_path / "a", 1.5, cams=("top", "wrist"), offset=3 * MS)
    ds = Dataset.open(tmp_path / "a")
    assert ds.check_episode(ep).status == "ready"
    e = ds.episode(ep)
    assert e.read().num_rows == 150 and sorted(e.cameras) == ["top", "wrist"]
    v = e.cameras["top"]
    assert v.t_ns.tolist() == [round(k * 1e9 / 30) + 3 * MS for k in range(45)]
    assert [number(f.image) for f in v] == list(range(45))
    # for looking: the nearest, the earlier of two equals; for training: never the future
    a, b = int(v.t_ns[10]), int(v.t_ns[11])
    near = v.frames([a, a + (b - a) // 2 - 1, b - 1, b])
    assert [f.number for f in near] == [10, 10, 11, 11]
    assert [number(f.image) for f in near] == [10, 10, 11, 11]
    assert [f.number for f in v.frames([a, b - 1, b], "last")] == [10, 10, 11]
    assert v.frames([0], "last")[0].image is None                # before the first frame
    m = e.manifest
    assert m["cameras"][0] == {"name": "top", "codec": "h264", "width": W, "height": H,
                               "fps": 30.0, "frames": 45, "lost": 0, "clock": "host",
                               "offset_ns": None, "synced": True}
    assert m["steps"]["rows"] == 150


def test_parts_every_two_seconds_and_each_decodes_alone(tmp_path):
    with Recorder.local(tmp_path / "a", "s", SCHEMA, cameras={"top": Camera()}) as rec:
        ep = rec.start_episode("pick", mode="demonstration")
        t0 = time.monotonic()
        k = 0
        while time.monotonic() - t0 < 4.6:
            rec.try_log(step(k))
            assert rec.try_log_frame("top", image(k % 128)) == "accepted"
            k += 1
            time.sleep(0.02)
    ds = Dataset.open(tmp_path / "a")
    parts = [p for p in ds.episode(ep).manifest["parts"] if p["stream_id"] == "cam.top"]
    assert len(parts) == 3 and sum(p["rows"] for p in parts) == k
    for p in parts:
        with av.open(str(tmp_path / "a" / p["path"])) as c:
            assert sum(1 for _ in c.decode(video=0)) == p["rows"]
    v = ds.episode(ep).cameras["top"]
    assert [number(f.image) for f in v] == [i % 128 for i in range(k)]
    steps = ds.episode(ep).read()["t_ns"].to_numpy()
    assert np.median(np.abs(v.t_ns - steps[:k])) < 5 * MS       # one clock


def test_control_loop_does_not_wait_and_losses_are_counted(tmp_path):
    big = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    took = []
    with Recorder.local(tmp_path / "a", "s", SCHEMA,
                        cameras={"top": Camera(max_queue=5)}) as rec:
        ep = rec.start_episode("pick", mode="demonstration")
        rec.try_log(step(0), t_ns=0)
        res = []
        for k in range(60):                                      # much faster than it encodes
            a = time.perf_counter()
            res.append(rec.try_log_frame("top", big, t_ns=k * MS))
            took.append(time.perf_counter() - a)
        rec.try_log(step(1), t_ns=60 * MS)
    lost = res.count("dropped")
    assert lost > 20 and sorted(took)[len(took) // 2] < 0.01
    assert rec.status().frames["top"]["dropped"] == lost
    v = Dataset.open(tmp_path / "a").episode(ep).cameras["top"]
    assert v.lost == lost and v.numbers.tolist() == [k for k, r in enumerate(res)
                                                     if r == "accepted"]
    assert Dataset.open(tmp_path / "a").check_episode(ep).status == "ready"


def test_holes_are_visible_and_send_a_required_camera_to_review(tmp_path):
    ok = record(tmp_path / "a", 3)
    bad = record(tmp_path / "a", 3, lost=range(20, 62))
    none = record(tmp_path / "a", 1, cams=())
    ds = Dataset.open(tmp_path / "a")
    v = ds.episode(bad).cameras["top"]
    assert v.gaps() == [{"after_ns": round(19e9 / 30), "before_ns": round(62e9 / 30),
                         "lost_frames": 42}]
    assert v.frames([1_300 * MS], max_age_ns=50 * MS)[0].image is None
    assert {a.decision for a in ds.admissions().values()} == {"eligible"}
    old = Rule().hash
    ds.set_rule(Rule(required_cameras=("top",)))
    a = ds.admissions()
    assert (a[ok].decision, a[ok].reasons) == ("eligible", [])
    assert (a[bad].decision, a[bad].reasons) == ("review", ["FRAMES_LOST"])
    assert (a[none].decision, a[none].reasons) == ("review", ["CAMERA_MISSING"])
    ds.decide(none, "accept", "blind on purpose")
    assert ds.admissions()[none].decision == "eligible"
    # rules without cameras keep the hash they had before cameras existed
    assert old == Rule.from_dict(Rule().to_dict()).hash
    assert set(Rule().to_dict()) == {"revision", "allowed_sources", "allowed_policies",
                                     "corrections", "accept_failures"}


def test_device_clock(tmp_path):
    with Recorder.local(tmp_path / "a", "s", SCHEMA, cameras={
            "known": Camera(clock="device", offset_ns=-7_000 * MS),
            "unknown": Camera(clock="device")}) as rec:
        ep = rec.start_episode("pick", mode="demonstration")
        for i in range(30):
            rec.try_log(step(i), t_ns=i * 10 * MS)
            rec.try_log_frame("known", image(i), device_t_ns=(7_000 + i * 10) * MS)
            rec.try_log_frame("unknown", image(i), t_ns=i * 10 * MS, device_t_ns=i)
        with pytest.raises(ValueError, match="device_t_ns"):
            rec.try_log_frame("known", image(0))
    ds = Dataset.open(tmp_path / "a")
    cams = ds.episode(ep).cameras
    assert cams["known"].synced and cams["known"].t_ns.tolist() == [i * 10 * MS
                                                                    for i in range(30)]
    assert not cams["unknown"].synced
    p = ds.layout.part_file(ep, "cam.known.idx", 0)
    assert pq.read_table(p)["device_ns"][3].as_py() == 7_030 * MS  # the original time is kept
    ds.set_rule(Rule(required_cameras=("known", "unknown")))
    assert ds.admissions()[ep].reasons == ["CLOCK_UNSYNCED"]


def test_bad_frames_are_refused(tmp_path):
    with pytest.raises(ValueError, match="camera name"):
        Recorder.local(tmp_path / "x", "s", SCHEMA, cameras={"Top/1": Camera()})
    with Recorder.local(tmp_path / "a", "s", SCHEMA, cameras={"top": Camera()}) as rec:
        with pytest.raises(RuntimeError, match="no open episode"):
            rec.try_log_frame("top", image(0))
        rec.start_episode("pick", mode="demonstration")
        for bad in (image(0)[:63], image(0).astype(np.float32), image(0)[..., 0]):
            with pytest.raises(SchemaError, match="even sides"):
                rec.try_log_frame("top", bad)
        with pytest.raises(KeyError):
            rec.try_log_frame("side", image(0))
        assert rec.try_log_frame("top", image(0), t_ns=5) == "accepted"
        with pytest.raises(SchemaError, match="size"):
            rec.try_log_frame("top", image(0, 32, 96), t_ns=6)
        assert rec.try_log_frame("top", image(0), t_ns=5) == "dropped"   # time stands still
        assert rec.try_log_frame("top", image(0), t_ns=-1) == "dropped"  # before the start
        rec.try_log(step(0), t_ns=0)
    v = next(iter(Dataset.open(tmp_path / "a"))).cameras["top"]
    assert (len(v.t_ns), v.lost) == (1, 1)


def test_changed_video_is_found(tmp_path):
    ep = record(tmp_path / "a")
    ds = Dataset.open(tmp_path / "a")
    p = ds.layout.part_file(ep, "cam.top", 0)
    data = bytearray(p.read_bytes())
    data[-50] ^= 1
    p.write_bytes(data)
    assert [i.code for i in ds.check_episode(ep).issues] == ["HASH_MISMATCH"]
    p.unlink()
    assert ds.check_episode(ep).issues[0].code == "MISSING_PART"


def test_crash_keeps_finished_parts(tmp_path):
    # a process of its own that really dies: Windows does not let go of open files otherwise
    r = subprocess.run([sys.executable, "-c", """
import os, sys, time
from robotdata_sdk import Camera, Recorder
from tests.test_video import MS, SCHEMA, image, step
rec = Recorder.local(sys.argv[1], "s", SCHEMA, cameras={"top": Camera()})
ep = rec.start_episode("pick", mode="demonstration")
for i in range(10):
    rec.try_log(step(i), t_ns=i * MS)
    rec.try_log_frame("top", image(i), t_ns=i * MS)
rec.flush()
assert rec.status().frames["top"]["durable"] == 10
rec.try_log_frame("top", image(11), t_ns=11 * MS)
time.sleep(0.3)
print(ep, flush=True)
os._exit(3)
""", str(tmp_path / "a")], capture_output=True, text=True, cwd=Path(__file__).parents[1])
    assert r.returncode == 3, r.stderr
    ep = r.stdout.strip()
    parts = tmp_path / "a" / "episodes" / ep / "parts"
    assert list(parts.glob(".*"))                             # the part it was writing
    again = Recorder.local(tmp_path / "a", "s", SCHEMA)
    assert again.recovered == [ep]
    assert not list(parts.glob(".*")) and (parts / "cam.top-000000.mp4").exists()
    again.close()


def test_auto_boundaries_keep_the_frames_before_the_start(tmp_path):
    with Recorder.local(tmp_path / "a", "s", SCHEMA,
                        cameras={"top": Camera(max_queue=1000)}) as rec:
        auto = rec.attach(MotionProfile(), task="pick")
        q = 0.0
        for i in range(400):
            t = i * 10 * MS
            q += 0.01 if i > 200 else 0
            if i % 4 == 0:
                auto.frame("top", image(i // 4 % 128), t)
            auto.sample({**step(0), "observation": np.array([q, 0], np.float32)}, t)
        auto.close()
    e = next(iter(Dataset.open(tmp_path / "a")))
    v = e.cameras["top"]
    assert v.lost == 0 and v.t_ns[0] < 40 * MS                   # the pre-roll second is there
    first = number(next(iter(v)).image)
    assert abs(first * 40 - 1010) <= 40


def test_one_video_per_attempt_for_a_player(tmp_path):
    ep = record(tmp_path / "a", 3, lost=range(30, 40), offset=50 * MS)
    v = Dataset.open(tmp_path / "a").episode(ep).cameras["top"]
    r = write_episode_video(v, tmp_path / "v.mp4")
    assert r["copied"] and r["start_ns"] == 50 * MS
    with av.open(str(tmp_path / "v.mp4")) as c:
        got = [(round(f.time * 1e3), number(f.to_ndarray(format="rgb24")))
               for f in c.decode(video=0)]
    assert got == [(round(k * 1e3 / 30), k) for k in range(90) if not 30 <= k < 40]
    jpg = contact_sheet({"top": v}, [60 * MS, 1_200 * MS], width=96)
    from io import BytesIO

    from PIL import Image
    im = np.asarray(Image.open(BytesIO(jpg)))
    assert im.shape == (H + 20, 2 * 96 + 4, 3)
    assert im[60, 110:180].mean(0)[0] > im[60, 110:180].mean(0)[1] + 10  # the hole is red


def _video_file(path, frames, fps=30, gop=2, codec="libx264"):
    with av.open(str(path), "w") as c:
        s = c.add_stream(codec, rate=fps)
        cc = s.codec_context
        cc.width, cc.height, cc.pix_fmt = W, H, "yuv420p"
        cc.gop_size, cc.max_b_frames = gop, 0
        if codec == "libx264":
            cc.options = {"x264-params": "scenecut=0"}
        for k in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(image(k), format="rgb24")):
                c.mux(p)
        for p in s.encode(None):
            c.mux(p)


@pytest.mark.parametrize("gop,copied,codec", [
    (5, [True, True], "libx264"), (12, [True, False], "libx264"),
    (2, [True, True], "libsvtav1")])
def test_attempts_in_one_foreign_file_do_not_mix(tmp_path, gop, copied, codec):
    """Two attempts of 10 frames in one MP4. A piece that does not begin with its own key
    frame is encoded again, so nothing of the neighbour comes along."""
    from types import SimpleNamespace

    from robotdata_sdk.video import _FileView
    _video_file(tmp_path / "f.mp4", range(20), gop=gop, codec=codec)
    ep = SimpleNamespace(dataset=SimpleNamespace(root=tmp_path))
    for n in (0, 1):
        st = {"stream_id": "observation.images.top", "uri": "f.mp4", "from_s": n / 3,
              "to_s": (n + 1) / 3, "fps": 30, "codec": "h264", "shape": [H, W, 3]}
        v = _FileView(ep, st, np.array([round(k * 1e9 / 30) for k in range(10)]))
        assert [number(f.image) for f in v] == [n * 10 + k for k in range(10)]
        r = write_episode_video(v, tmp_path / "o.mp4")
        assert r["copied"] is copied[n]
        with av.open(str(tmp_path / "o.mp4")) as c:
            assert [number(f.to_ndarray(format="rgb24")) for f in c.decode(video=0)] == \
                [n * 10 + k for k in range(10)]


def test_training_gets_the_last_frame_and_a_mask(tmp_path):
    record(tmp_path / "a", 2, lost=range(20, 30))
    ds = Dataset.open(tmp_path / "a")
    ds.publish()
    with ds.training_run("r1", cameras=["top"], image_size=(32, 48)) as run:
        seen = {}
        for b in run.begin_epoch(0).batches(16):
            assert b.images["top"].shape[1:] == (32, 48, 3)
            for i, t in enumerate(b.t_ns):
                a = np.repeat(np.repeat(b.images["top"][i], 2, 0), 2, 1)
                seen[int(t)] = number(a) if b.image_mask["top"][i] else None
                assert b.image_mask["top"][i] or not b.images["top"][i].any()
            run.report(b.ids)
    assert len(seen) == 200
    for t, k in seen.items():
        last = max(j for j in range(60) if j not in range(20, 30) and round(j * 1e9 / 30) <= t)
        assert k == (last if t - round(last * 1e9 / 30) <= 50 * MS else None), t
    with ds.training_run("r2", cameras=["side"], image_size=(8, 8)) as run:
        b = next(run.begin_epoch(0).batches(4))
        assert not b.image_mask["side"].any()


def test_training_with_torch_workers_reads_the_same_pictures(tmp_path):
    torch = pytest.importorskip("torch")
    record(tmp_path / "a", 1)
    ds = Dataset.open(tmp_path / "a")
    ds.publish()
    got = []
    for n in (0, 2):
        with ds.training_run(f"r{n}", cameras=["top"]) as run:
            got.append([(b.ids, b.images["top"]) for b in
                        run.begin_epoch(0).torch_loader(16, num_workers=n)])
    for (i1, x1), (i2, x2) in zip(*got, strict=True):
        assert i1 == i2 and torch.equal(x1, x2)


def test_export_to_lerobot(tmp_path):
    record(tmp_path / "a", 1, cams=("top", "wrist"), rate=100)
    record(tmp_path / "a", 1, cams=("top", "wrist"), rate=100, lost=range(20, 40))
    rep = export_lerobot(tmp_path / "a", tmp_path / "lr", fps=100)
    assert len(rep.episodes) == 1 and rep.skipped[0]["reason"] == "FRAMES_LOST"
    assert rep.skipped[0]["steps_without_a_recent_frame"]["observation.images.top"] > 10
    info = json.loads((tmp_path / "lr/meta/info.json").read_text())
    assert info["features"]["observation.images.top"]["shape"] == [H, W, 3]
    back = import_lerobot(tmp_path / "lr", tmp_path / "b")
    e = Dataset.open(tmp_path / "b").episode(back.ready[0])
    v = e.cameras["observation.images.wrist"]
    assert [number(f.image) for f in v] == list(range(100))
    record(tmp_path / "a", 1, cams=("top",), rate=100)
    with pytest.raises(ExportError, match="same cameras"):
        export_lerobot(tmp_path / "a", tmp_path / "x", fps=100)


def test_real_lerobot_reads_our_cameras(tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    record(tmp_path / "a", 1, rate=100)
    record(tmp_path / "a", 0.5, rate=100)
    export_lerobot(tmp_path / "a", tmp_path / "lr", fps=100)
    ds = LeRobotDataset("robotdata/cams", root=tmp_path / "lr")
    assert (ds.num_episodes, ds.num_frames) == (2, 150)
    for i in (0, 37, 99, 100, 149):
        img = (ds[i]["observation.images.top"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        assert number(img) == i % 100


def test_hdf5_frames(tmp_path):
    h5py = pytest.importorskip("h5py")
    (tmp_path / "h").mkdir()
    with h5py.File(tmp_path / "h" / "e.hdf5", "w") as f:
        f["/observations/qpos"] = f["/action"] = np.zeros((20, 2), np.float32)
        f["/timestamps"] = np.arange(20) / 30
        f["/observations/images/top"] = np.stack([image(k) for k in range(20)])
    import_hdf5(tmp_path / "h", tmp_path / "a", source_id="x")
    e = next(iter(Dataset.open(tmp_path / "a")))
    v = e.cameras["top"]
    assert [number(f.image) for f in v] == list(range(20)) and round(v.fps) == 30
    assert not write_episode_video(v, tmp_path / "v.mp4")["copied"]
    with av.open(str(tmp_path / "v.mp4")) as c:
        assert [number(f.to_ndarray(format="rgb24")) for f in c.decode(video=0)] == \
            list(range(20))
    export_lerobot(tmp_path / "a", tmp_path / "lr", fps=30)
    assert (tmp_path / "lr/videos/observation.images.top/chunk-000/file-000.mp4").exists()


def test_c04_nothing_is_hidden_in_a_recording_with_faults(tmp_path):
    """C04: a lost frame, a camera clock 70 ms ahead, a command unlike the prediction and a
    file changed later."""
    with Recorder.local(tmp_path, "arm-01", SCHEMA, cameras={
            "top": Camera(clock="device", offset_ns=-70 * MS, max_queue=1000)}) as rec:
        ep_id = rec.start_episode("pick", mode="demonstration")
        for i in range(100):
            rec.try_log({**step(i), "action_pred": np.full(2, 5, np.float32)}, t_ns=i * 10 * MS)
        for k in range(30):
            if k != 12:                                       # the camera skipped one
                rec.try_log_frame("top", image(k), device_t_ns=round(k * 1e9 / 30) + 70 * MS)
        rec.end_episode("success")
    ds = Dataset.open(tmp_path)
    ep = ds.episode(ep_id)
    t = ep.read()
    assert set(np.ravel(t["action_sent"].to_pylist())) == {1.0}
    assert set(np.ravel(t["action_pred"].to_pylist())) == {5.0}
    cam = ep.cameras["top"]
    assert abs(int(cam.t_ns[1]) - 33_333_333) < 2000          # back on the clock of the steps
    assert [round(g["before_ns"] / MS) for g in cam.gaps()] == [433]
    ds.publish()
    with ds.training_run("c04", mode="fixed", cameras=["top"]) as run:
        for b in run.begin_epoch(0).batches(1):
            now, k = int(b.t_ns[0]), number(b.images["top"][0])
            if b.image_mask["top"][0]:                        # no frame from the future
                assert round(k * 1e9 / 30) <= now + 1000 and k != 12, now
    part = next((tmp_path).rglob("cam.top-000000.mp4"))
    part.write_bytes(part.read_bytes()[:-1] + b"x")
    assert Dataset.open(tmp_path).episode(ep_id).check().status != "ready"
