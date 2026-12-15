"""C01 acceptance script: run on a machine without network after an offline install.

    python scripts/c01_offline.py <workdir>

Records three attempts, moves the archive to another folder (as if to another machine),
then checks that time, values, masks and hashes match and that a snapshot and a training
epoch work. Exits non-zero on any mismatch. Uses only the core package (no torch, no gym).
"""

import json
import shutil
import socket
import sys
from pathlib import Path

import numpy as np

from robotdata_sdk import Dataset, Recorder, SourceSchema
from robotdata_sdk.quality import mask_hash, target_mask


def no_network(*args, **kwargs):
    raise OSError("network access attempted during C01")


socket.socket.connect = no_network          # belt and braces: any connect attempt fails
socket.create_connection = no_network

work = Path(sys.argv[1] if len(sys.argv) > 1 else "c01-work")
if work.exists():
    shutil.rmtree(work)
schema = SourceSchema.from_dict({
    "name": "arm-v1",
    "observation": {"state": {"dtype": "float32", "shape": [6], "unit": "rad"}},
    "action": {"dtype": "float32", "shape": [6], "unit": "rad"},
})
src = work / "machine-a" / "runs"
expected = {}
with Recorder.local(src, source="arm-01", schema=schema) as rec:
    for e in range(3):
        ep = rec.start_episode("pick", mode="demonstration")
        rows = []
        for i in range(50):
            q = np.sin(np.arange(6) + e + i * 0.05).astype(np.float32)
            human = 20 <= i < 30
            step = {"observation": q, "action_sent": q + 0.01,
                    "action_source": "human", "intervention": human}
            rec.try_log(step, t_ns=i * 10_000_000)
            rows.append((i * 10_000_000, q))
        rec.end_episode("success")
        expected[ep] = rows
before = {}
ds_a = Dataset.open(src)
for ep in ds_a.episodes():
    t = ep.read()
    before[ep.episode_id] = (ep.manifest["parts"],
                             mask_hash(target_mask(t, ep.meta, "actions")))
dst = work / "machine-b" / "runs"
shutil.copytree(src, dst)
shutil.rmtree(work / "machine-a")

ds = Dataset.open(dst)
problems = []
for c in ds.verify():
    if c.status != "ready" or c.issues:
        problems.append(f"{c.episode_id}: {c.status} {c.issues}")
for ep_id, rows in expected.items():
    ep = ds.episode(ep_id)
    t = ep.read()
    if t["t_ns"].to_pylist() != [r[0] for r in rows]:
        problems.append(f"{ep_id}: time differs")
    got = np.asarray(t["observation.state"].to_pylist(), np.float32)
    if not np.array_equal(got, np.stack([r[1] for r in rows])):
        problems.append(f"{ep_id}: values differ")
    parts, mh = before[ep_id]
    if ep.manifest["parts"] != parts:
        problems.append(f"{ep_id}: part hashes differ")
    if mask_hash(target_mask(t, ep.meta, "actions")) != mh:
        problems.append(f"{ep_id}: mask differs")
snap = ds.publish(reason="C01").snapshot
with ds.training_run("c01", mode="fixed", seed=1) as run:
    view = run.begin_epoch(0)
    for b in view.batches(16):
        run.report(b.ids)
    run.end_epoch(0)
    used = run.usage()["samples"]
if used != 150:
    problems.append(f"training used {used} samples, expected 150")
report = {"episodes": len(ds), "snapshot": snap.id, "used_samples": used,
          "problems": problems}
print(json.dumps(report, indent=2))
sys.exit(1 if problems else 0)
