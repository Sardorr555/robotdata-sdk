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
| 9 | Importers: LeRobot v3, HDF5, RLDS; dedup by origin id; error report | §10 | M1 |
| 10 | Export to LeRobot v3 with round-trip check | §10 | M1 |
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
| C04 (part) | Changed source file is detected and quarantined | `tests/test_recorder.py`, `tests/test_cli.py` |
| C08 (part) | Queue overflow: losses equal the drop counter; process crash keeps durable parts, episode marked incomplete | `tests/test_recorder.py` |
| §20 (part) | `try_log` p99 ≤ 2 ms for a small packet | `tests/test_recorder.py` |

Still missing for C01: install from a local wheel with the network off. C08: jitter and 1 s / 4 s pauses (needs part 6).
