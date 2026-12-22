"""Record, publish and train with nothing but the installed package."""

import sys

import numpy as np

from robotdata_sdk import Dataset, Recorder, SourceSchema

root = sys.argv[1]
schema = SourceSchema.from_dict({
    "schema_version": 1, "name": "arm",
    "observation": {"state": {"dtype": "float32", "shape": [6], "unit": "rad"}},
    "action": {"dtype": "float32", "shape": [6], "unit": "rad"}})
with Recorder.local(root, source="arm-01", schema=schema) as rec:
    for k in range(3):
        rec.start_episode("pick", mode="demonstration")
        for i in range(50):
            q = np.full(6, k + i / 50, np.float32)
            rec.try_log({"observation": {"state": q}, "action_sent": q,
                         "action_source": "human"}, t_ns=i * 20_000_000)
        rec.end_episode("success")
ds = Dataset.open(root)
ds.publish()
with ds.training_run("smoke") as run:
    for batch in run.begin_epoch(0).batches(32):
        run.report(batch.ids)
    run.end_epoch(0)
    assert run.usage()["samples"] == 150, run.usage()["samples"]
print("recorded 3 attempts, trained on 150 steps")
