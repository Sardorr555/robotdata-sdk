"""Regenerate fixtures/lerobot_v3_tiny with the real LeRobot writer (reference fixture).

Needs lerobot[dataset]==0.7.1 (Python 3.12). Not used by the test suite at run time:
the generated folder is committed so tests run without LeRobot installed.

    python fixtures/make_lerobot_fixture.py fixtures/lerobot_v3_tiny
"""

import shutil
import sys
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

out = Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures/lerobot_v3_tiny").resolve()
if out.exists():
    shutil.rmtree(out)

H, W = 24, 32
features = {
    "observation.state": {"dtype": "float32", "shape": (6,),
                          "names": ["j1", "j2", "j3", "j4", "j5", "j6"]},
    "action": {"dtype": "float32", "shape": (6,), "names": ["j1", "j2", "j3", "j4", "j5", "j6"]},
    "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    "next.success": {"dtype": "bool", "shape": (1,), "names": None},
    "observation.images.top": {"dtype": "video", "shape": (H, W, 3),
                               "names": ["height", "width", "channels"]},
    "observation.images.wrist": {"dtype": "video", "shape": (H, W, 3),
                                 "names": ["height", "width", "channels"]},
}
ds = LeRobotDataset.create(repo_id="robotdata/tiny_arm", fps=10, features=features, root=out,
                           robot_type="sim_arm", use_videos=True)
rng = np.random.default_rng(7)
tasks = ["pick the cube", "place the cube", "pick the cube"]
for ep, (n, task) in enumerate(zip([12, 9, 15], tasks, strict=True)):
    q = rng.uniform(-1, 1, 6).astype(np.float32)
    for i in range(n):
        act = (q + 0.05).astype(np.float32)
        top = np.full((H, W, 3), (ep * 60 + i * 10) % 255, dtype=np.uint8)
        wrist = np.full((H, W, 3), (255 - i * 10) % 255, dtype=np.uint8)
        last = i == n - 1
        ds.add_frame({
            "observation.state": q,
            "action": act,
            "next.reward": np.array([1.0 if last and ep != 1 else 0.0], np.float32),
            "next.done": np.array([last]),
            "next.success": np.array([last and ep != 1]),
            "observation.images.top": top,
            "observation.images.wrist": wrist,
            "task": task,
        })
        q = act
    ds.save_episode()
ds.finalize()
print("written", out)
for p in sorted(out.rglob("*")):
    if p.is_file():
        print(f"{p.stat().st_size:8d}  {p.relative_to(out)}")
