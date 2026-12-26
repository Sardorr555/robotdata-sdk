# Roadmap: stage 1

Status of the open SDK against the stage-1 spec. Paid platform work lives in `robotdata-platform`.

| # | Part | Spec | Status |
|---|---|---|---|
| 1 | Data contract v1: source schema, step columns, schema hash, NaN/shape checks | §08 | done |
| 2 | Local storage: Parquet parts (2 s / 16 MiB), fsync + atomic rename, SHA-256, SQLite journal, manifest | §09 | done |
| 3 | Recorder: non-blocking `try_log`, accepted/durable/dropped counters, flush/close, crash recovery | §07, §09 | done |
| 4 | Gymnasium wrapper: no fake last action, terminated vs truncated, success key | §07, §13 | done |
| 5 | `Dataset.open`, verify, CLI `doctor` / `scan` / `verify` | §10, §13 | done |
| 6 | Episode boundaries from a motion profile (no events), 1 s pre-roll, 60 s technical segments in review | §07 | done |
| 7 | Video streams (MP4 parts, frame time index), device clocks, holes, nearest-frame viewing, last-frame training with a 50 ms mask, required cameras | §08 | done |
| 8 | Storage quota: warn at 80 %, stop at 95 % with a recorded loss interval, resume in a new episode | §09 | done |
| 9a | Importer: LeRobot v3 (shared files, cameras referenced in place, field map, dedup, error report) | §10 | done |
| 9b | Importer: HDF5 (one episode per file, cameras in place, external links refused) | §10, §18 | done |
| 9c | Importer: RLDS via TFDS (no invented last action, terminated vs truncated, invalid excluded) | §10 | done |
| 9d | Exporting recorded cameras and HDF5 frames to LeRobot | §10 | done |
| 9e | Importing camera frames from RLDS | §10 | later |
| 10 | Export to LeRobot v3, read back and compared; verified with LeRobot 0.7.1 itself | §10 | done |
| 11 | Admission rule v1 with reason codes, intervention intervals and target masks, manual decisions, revocation | §11 | done |
| 12 | Immutable snapshots, canonical composition hash, split pinning per origin, atomic `latest`, diff, revert | §12 | done |
| 13 | Loader: `fixed` and `follow_latest`, deterministic order, DataLoader workers, resume | §14 | done |
| 14 | Training journal: included / read / used, micro-batches, cancelled steps, checkpoints, rollback; MASK_UNSUPPORTED on export | §14 | done |
| 15 | Local Rerun viewer | §04 | M2 |
| 16 | Sync client to the Team API (`robotdata sync`), protocol in `docs/protocol.md` | §09, §16 | done |
| 17 | Training on Team versions: pull into a cache, runs and steps reported from the journal, outages, revocation (`robotdata pull`, `robotdata report`) | §12, §14, §16 | done |
| 18 | MCP server for local archives (`robotdata mcp`), so an AI can review, publish, import and export | – | done |
| 19 | `robotdata upload`: datasets and archives into a Team server; versions with camera files | – | done |

## Acceptance tests covered so far

| Test | What is checked | Where |
|---|---|---|
| C01 | Wheel installed from local files, network cut (network namespace in CI), 3 attempts recorded and moved: time, values, masks, hashes match; snapshot and training work | `scripts/c01_offline.py`, `tests/test_c01.py`, CI `c01-offline-wheel` |
| C02 | 20 Gymnasium attempts: reset, success, time-limit truncation, no shifted actions, no fake last action | `tests/test_gym.py` |
| C03 | 2 good + 1 defective episode each of LeRobot, HDF5, RLDS: 6 ready, 3 errors with path and reason, re-import makes no duplicates, shared LeRobot file split, export read back | `tests/test_c03.py` (+ `test_lerobot.py`, `test_hdf5.py`, `test_rlds.py`) |
| C04 | Skipped frame, camera clock offset, command unlike the prediction, changed part or source video: all visible, no frame from the future | `tests/test_video.py`, `tests/test_recorder.py`, `tests/test_lerobot.py` |
| C08 | Jitter below threshold: no start; 1 s pause: one attempt, 4 s pause: two; queue overflow and quota losses counted; crash keeps durable parts, episode incomplete | `tests/test_auto.py`, `tests/test_recorder.py` |
| C05 | 100 attempts, 10 added at position 40 (1 failure, 1 damaged): catalogue 110, current pass 100, next 108, fixed 100/100 | `tests/test_m2.py` |
| C06 | 0 vs 2 DataLoader workers (fork and spawn) give the same batches, no duplicates; resume after 40 confirmed gives the same 60 ids in order, also with a newer snapshot | `tests/test_m2.py` |
| C07 | Test fragment under a new id, another schema, an attempt without an end: all excluded with reasons, working version kept | `tests/test_m2.py` |
| C10 | Two micro-batches + step, cancelled step, correction mask, export blocked with MASK_UNSUPPORTED | `tests/test_m2.py` |
| §20 (part) | `try_log` p99 ≤ 2 ms for a small packet | `tests/test_recorder.py` |

Still open: C09 (pilot on a real robot).
