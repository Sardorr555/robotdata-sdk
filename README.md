# robotdata-sdk

Open-source Python SDK for robot learning data (Community edition).

Connect a robot application or a Gymnasium environment once. The SDK then records every attempt automatically, validates finished episodes and keeps a versioned local dataset that a PyTorch training loop can follow. It works fully offline, with no account.

> Status: alpha. Everything below works and is tested on Linux, Windows and macOS (Python 3.10 to
> 3.12); the file format is version 1. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Install

```bash
pip install "robotdata-sdk @ git+https://github.com/Sardorr555/robotdata-sdk"
robotdata doctor
```

Only numpy and pyarrow come with it. Add what you need: `robotdata-sdk[video]` (cameras),
`[torch]`, `[gym]`, `[hdf5]`, `[rlds]`, `[lerobot]`.

## Quick start

```python
import gymnasium as gym
from robotdata_sdk import Recorder, Dataset

with Recorder.local("./runs", source="sim-01") as rec:
    env = rec.wrap_gymnasium(gym.make("CartPole-v1"), task="balance",
                             mode="train_rollout", policy_id="random@0")
    obs, info = env.reset(seed=0)
    while True:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        if terminated or truncated:
            break
    env.close()

ds = Dataset.open("./runs")
for ep in ds.episodes():
    print(ep, ep.read().num_rows, ep.check().status)
```

Your own robot loop, without Gymnasium:

```python
rec = Recorder.local("./runs", source="arm-01", schema="schemas/arm-v1.example.json")
rec.start_episode("pick", mode="demonstration")
rec.try_log({"observation": {"state": q, "gripper": g}, "action_sent": cmd,
             "action_source": "human"})   # never blocks: "accepted" or "dropped"
rec.end_episode(outcome="success")
rec.close()
```

### Cameras

```python
from robotdata_sdk import Camera, Recorder

rec = Recorder.local("./runs", source="arm-01", schema=schema,
                     cameras={"top": Camera(fps=30), "wrist": Camera(fps=30, pixel_format="bgr24")})
rec.start_episode("pick", mode="demonstration")
rec.try_log_frame("top", image)          # uint8 (height, width, 3); returns at once
```

Encoding (H.264) runs in a thread per camera and does not hold up the control loop. A frame it
cannot keep up with is "dropped" and stays visible as a hole. Pass `t_ns` if you know when the
frame was taken. A camera with its own clock gets `Camera(clock="device", offset_ns=...)` and
`device_t_ns`; without the offset it is marked as not synchronised.

```python
ep.cameras["top"].frames([t_ns])         # nearest frame, the earlier one of two equals
ds.set_rule(Rule(required_cameras=("top",)))   # blind or unsynchronised attempts go to review
ds.training_run("exp", cameras=["top"], image_size=(224, 224))
# batch.images["top"]: the last frame not later than the step; batch.image_mask: False if it is
# older than 50 ms (max_frame_age_ms in the rule)
```

Encoding uses the x264 inside [PyAV](https://pyav.org), a separate package under its own licences
(x264 is GPL); mind them if you ship a closed product with it inside.

No task events in your app? Let the motion profile cut episodes (start at |ω| > 0.05 rad/s for
200 ms with 1 s of pre-roll, stop after 3 s below 0.02 rad/s), or cut 60 s technical segments:

```python
from robotdata_sdk.auto import MotionProfile, SegmentProfile

auto = rec.attach(MotionProfile(), task="wipe", mode="demonstration")
for t_ns, step in robot_stream():        # step as for try_log, t_ns from a monotonic clock
    auto.sample(step, t_ns)
auto.close()
```

`Recorder.local(..., quota_bytes=50 * 2**30)` warns at 80 % of the quota (or of the disk), stops
taking frames at 95 % with the loss interval written into the episode, and continues in a new
episode once space is back.

```bash
robotdata doctor
robotdata scan ./runs
robotdata verify ./runs
```

### Existing datasets: LeRobot v3, HDF5, RLDS

```bash
robotdata scan path/to/lerobot_dataset                 # structure, field map, first steps
robotdata import lerobot path/to/lerobot_dataset --into ./runs --action-source human
robotdata export lerobot ./runs ./export_v3            # new folder, read back and compared
```

HDF5 (one episode per file, ALOHA layout) and RLDS (TFDS folder) work the same way:

```bash
robotdata scan path/to/hdf5_folder
robotdata import hdf5 path/to/hdf5_folder --into ./runs          # --fps if no /timestamps
robotdata import rlds path/to/tfds_dataset --into ./runs --fps 10 --map map.json
```

`robotdata scan` shows how every field will be mapped. Fields it cannot map (e.g. RLDS
images for now) must be set to `"ignore"` in a JSON map before importing; nothing is dropped
silently. Importing twice creates no duplicates. Videos stay where they are and are checked by SHA-256.
Broken episodes are reported with path, field and a suggested fix; good ones still import.

## Planned features (stage 1)

- Automatic recording from app events or a motion profile, plus a Gymnasium wrapper
- Crash-safe local storage: Parquet and MP4 parts, SHA-256 per part, SQLite queue
- Import of LeRobotDataset v3, HDF5 and RLDS, export to LeRobot v3
- Quality rules with reason codes and operator-intervention masks
- Immutable snapshots, diff, `fixed` and `follow_latest` reading modes
- PyTorch loader and a training journal (included → read → used on a confirmed optimizer step)
- CLI: `doctor`, `scan`, `watch`, `verify`, `sync`, `export`

### Train on a growing dataset

```python
from robotdata_sdk import Dataset

ds = Dataset.open("./runs")
with ds.training_run("experiment-7", mode="follow_latest", seed=42) as run:
    for epoch in range(5):
        view = run.begin_epoch(epoch)           # pins one snapshot for the epoch
        for batch in view.torch_loader(batch_size=32, num_workers=2):
            loss = (criterion(model(batch.observation["state"]), batch.action)
                    * batch.mask).mean()        # mask: only real training targets
            step(loss)
            run.report(batch.ids)               # confirms an optimizer step
        run.end_epoch(epoch, checkpoint="ckpt.pt")
```

```bash
robotdata review ./runs        # eligible / review / excluded, with reason codes
robotdata decide ./runs 3f2a accept --reason "checked the video"
robotdata publish ./runs       # new snapshot if anything changed
robotdata snapshots ./runs --history
```

### Train on versions from a Team server

```python
ds = Dataset.connect("https://team.example.com", "<dataset id>", cache="./cache")
with ds.training_run("experiment-7", mode="follow_latest", policy_id="pick-v4",
                     resume="auto") as run:
    if run.resumed:
        point = run.resume_from_checkpoint()    # load point["checkpoint"]; None: no weights yet
    for epoch in range(run.next_epoch, 5):
        ...                                     # exactly the loop above
```

The key comes from `ROBOTDATA_KEY` (a trainer key from the web app). Versions are copied into the
cache, checked by SHA-256 and shared between runs, so only new files are downloaded. Reads, steps
and metrics are written to a journal on disk and delivered in the background: training never waits
for the network. If the server is away at an epoch boundary, the run goes on with the version it
has and says so; `robotdata report ./cache` delivers what is left after the process ended. If a
version was revoked, reading stops with `SnapshotUnavailable`.

After a crash, start the same script again: `run.resume_from_checkpoint()` returns the last saved
weights and takes the steps made after them out of the history. A complete script is
[examples/train_remote.py](examples/train_remote.py). With several GPU processes, let one of them own the run.

`robotdata pull ./cache --server ... --dataset ...` makes the same copy without training.

`fixed` keeps one snapshot for the whole run. Micro-batches are passed as
`run.report(ids, {"optimizer_step": False})`, a cancelled step as `{"skipped": True}`.
`ds.training_run(..., resume=True)` (or `"auto"` on a server dataset) continues an interrupted epoch on the same snapshot and order.

### Bring an existing dataset to a Team server

```bash
export ROBOTDATA_KEY=...        # a researcher key
robotdata upload ./my_dataset --server https://team.example.com --dataset <id> --scan-only
robotdata upload ./my_dataset --server https://team.example.com --dataset <id> \
    --map map.json --fps 30 --task "open the box"
```

It takes a LeRobot v3, HDF5 or RLDS folder, a `.zip`, or a robotdata archive (camera files are
sent along). An interrupted upload goes on with `--resume <upload>`; importing twice makes no
duplicates.

### Let an AI work with it

`robotdata mcp ./recordings` is an MCP server for the archives in one folder: an AI program looks
at recordings, decides on them, publishes versions, imports and exports datasets. It cannot leave
that folder. Install `robotdata-sdk[mcp]` (Python 3.11 or
newer), then for example

```bash
claude mcp add robotdata -- robotdata mcp /path/to/recordings
```

or, in programs with a JSON file, `{"mcpServers": {"robotdata": {"command": "robotdata", "args":
["mcp", "/path/to/recordings"]}}}`. Add `--server https://... --dataset ...` and the
`ROBOTDATA_KEY` variable to let it send recordings to your Team server; the AI cannot choose
another address. A Team server has its own, larger MCP server at `/mcp`.

## Layout

| Path | Contents |
|---|---|
| `src/robotdata_sdk/` | Library core |
| `src/robotdata_sdk/cli/` | Command line interface |
| `src/robotdata_sdk/adapters/` | LeRobot, HDF5, RLDS, Gymnasium adapters |
| `schemas/` | JSON schemas (data contract v1) |
| `examples/` | Simulator, LeRobot archive and PyTorch examples |
| `fixtures/` | Small test datasets |
| `docs/` | Documentation |
| `tests/` | Tests |

### Send to a Team server (optional)

Nothing leaves the machine unless you run sync. The source key comes from the Team web app:

```bash
export ROBOTDATA_KEY=rdk_src_...
robotdata sync ./runs --server https://team.example.com --dataset <dataset-id>
```

Parts are confirmed by the server before they count as sent; retries wait 1–60 s; after a
restart only missing parts are sent. See [docs/protocol.md](docs/protocol.md).

## Knowledge graph (Graphify)

`graphify-out/` holds a [Graphify](https://pypi.org/project/graphifyy/) graph of the code
(`graph.html` to browse, `GRAPH_REPORT.md` for the overview). The project-scoped skill for
Claude Code and other agents is in `.claude/` and `.agents/`; `CLAUDE.md` tells assistants to
query the graph before grepping.

```bash
uv tool install graphifyy        # once per machine; the hooks in .claude/settings.json call it
graphify update .                # after code changes: AST only, offline, no API cost
graphify query "how does follow_latest pick a snapshot"
graphify callers export_lerobot
```

The committed graph covers code only (`graphify extract . --code-only`). Run `/graphify .` in
your assistant to add the docs (README, roadmap) as concepts.

## Development

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

Supported: Python 3.10–3.12, Linux x86-64.

## License

Apache-2.0. See [LICENSE](LICENSE).
