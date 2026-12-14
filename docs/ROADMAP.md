# Roadmap: stage 1

Status of the open SDK against the stage-1 spec. Paid platform work lives in `robotdata-platform`.

| # | Part | Spec | Status |
|---|---|---|---|
| 1 | Data contract v1: source schema, step columns, schema hash, NaN/shape checks | §08 | done |
| 2 | Local storage: Parquet parts (2 s / 16 MiB), fsync + atomic rename, SHA-256, SQLite journal, manifest | §09 | done |
| 3 | Recorder: non-blocking `try_log`, accepted/durable/dropped counters, flush/close, crash recovery | §07, §09 | done |
| 4 | Gymnasium wrapper: no fake last action, terminated vs truncated, success key | §07, §13 | done |
| 5 | `Dataset.open`, verify, CLI `doctor` / `scan` / `verify` | §10, §13 | done |
| 6 | Episode boundaries from motion profile (no events), 1 s pre-roll ring buffer, 60 s segments | §07 | next |
| 7 | Video streams (MP4 parts, frame time index), nearest-frame alignment, 50 ms mask | §08 | next |
| 8 | Disk quota: warn at 80%, stop at 95%, record loss interval | §09 | next |
| 9a | Importer: LeRobot v3 (shared files, cameras referenced in place, field map, dedup, error report) | §10 | done |
| 9b | Importer: HDF5 (one episode per file, cameras in place, external links refused) | §10, §18 | done |
| 9c | Importer: RLDS via TFDS (no invented last action, terminated vs truncated, invalid excluded) | §10 | done |
| 9d | Importing camera frames from RLDS / exporting raw HDF5 frames to LeRobot (needs video encoding) | §10 | with part 7 |
| 10 | Export to LeRobot v3, read back and compared; verified with LeRobot 0.7.1 itself | §10 | done |
| 11 | Quality rules and reason codes, intervention masks, manual decisions | §11 | M2 |
| 12 | Immutable snapshots, canonical composition hash, diff, `latest` pointer | §12 | M2 |
| 13 | PyTorch loader: `fixed` and `follow_latest`, resumable sampler | §14 | M2 |
| 14 | Training journal: included / read / used on confirmed optimizer step | §14 | M2 |
| 15 | Local Rerun viewer | §04 | M2 |
| 16 | Sync client to the Team API | §16 | M3 |

## Acceptance tests covered so far

| Test | What is checked | Where |
|---|---|---|
| C01 (part) | Offline record of 3 attempts, archive moved, values, time and hashes match | `tests/test_recorder.py` |
| C02 | 20 Gymnasium attempts: reset, success, time-limit truncation, no shifted actions, no fake last action | `tests/test_gym.py` |
| C03 | 2 good + 1 defective episode each of LeRobot, HDF5, RLDS: 6 ready, 3 errors with path and reason, re-import makes no duplicates, shared LeRobot file split, export read back | `tests/test_c03.py` (+ `test_lerobot.py`, `test_hdf5.py`, `test_rlds.py`) |
| C04 (part) | Changed part file or source video is detected and quarantined | `tests/test_recorder.py`, `tests/test_lerobot.py` |
| C08 (part) | Queue overflow: losses equal the drop counter; process crash keeps durable parts, episode marked incomplete | `tests/test_recorder.py` |
| §20 (part) | `try_log` p99 ≤ 2 ms for a small packet | `tests/test_recorder.py` |

Still missing for C01: install from a local wheel with the network off. C08: jitter and 1 s / 4 s pauses (needs part 6).
