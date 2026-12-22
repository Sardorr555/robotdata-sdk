# Graph Report - robotdata-sdk  (2026-12-22)

## Corpus Check
- 46 files · ~36,663 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 859 nodes · 2633 edges · 29 communities (25 shown, 4 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 259 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `085e6d7c`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- lerobot.py
- numpy
- Recorder
- Command line interface
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- hdf5.py
- import_lerobot
- Recorder acceptance tests (C01, C02, C08)
- load
- Snapshot verification and diff
- TrainingRun
- sync.py
- rlds.py
- SchemaError
- Gymnasium wrapper tests
- EpochView
- Dataset
- Layout
- SourceSchema
- rlds.py
- Project root
- sys
- write_imported_episode
- main
- test_auto.py
- training.py

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 58 edges
2. `SourceSchema` - 42 edges
3. `Layout` - 39 edges
4. `import_lerobot()` - 39 edges
5. `export_lerobot()` - 38 edges
6. `import_rlds()` - 37 edges
7. `import_hdf5()` - 35 edges
8. `Recorder` - 32 edges
9. `read_json()` - 30 edges
10. `record()` - 30 edges

## Surprising Connections (you probably didn't know these)
- `test_velocity_field_and_calibration()` --uses--> `MotionProfile`  [INFERRED]
  tests/test_auto.py → src/robotdata_sdk/auto.py
- `test_segments_share_session_and_stay_in_review()` --uses--> `SegmentProfile`  [INFERRED]
  tests/test_auto.py → src/robotdata_sdk/auto.py
- `test_finds_dataset_and_structure()` --calls--> `RLDSSource`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_fixture_shape_matches_c03_requirements()` --calls--> `LeRobotSource`  [INFERRED]
  tests/test_lerobot.py → src/robotdata_sdk/adapters/lerobot.py
- `test_c10_microbatches_cancel_mask_export()` --calls--> `export_lerobot()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/adapters/lerobot.py

## Import Cycles
- None detected.

## Communities (29 total, 4 thin omitted)

### Community 0 - "lerobot.py"
Cohesion: 0.12
Nodes (8): _hf_type(), _import_record(), atomic_write_bytes(), atomic_write_json(), fsync_dir(), read_json(), sha256_file(), utc_now_iso()

### Community 1 - "numpy"
Cohesion: 0.20
Nodes (10): arm_schema(), test_velocity_field_and_calibration(), test_clock_running_backwards_is_excluded(), test_schema_file_persisted(), test_bad_schema(), test_coerce_copies_input(), test_missing_action_stays_missing(), test_rejects_nan_and_wrong_shape() (+2 more)

### Community 3 - "Recorder"
Cohesion: 0.07
Nodes (10): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, RecorderStatus (+2 more)

### Community 4 - "Command line interface"
Cohesion: 0.08
Nodes (24): TinyRlds, is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import() (+16 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.16
Nodes (28): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+20 more)

### Community 6 - "CI workflow"
Cohesion: 0.08
Nodes (33): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, jobs, c01-offline-wheel, lerobot-reference, oldest-deps (+25 more)

### Community 7 - "hdf5.py"
Cohesion: 0.12
Nodes (21): default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, import_hdf5(), _natural_key(), _plain(), signature() (+13 more)

### Community 8 - "import_lerobot"
Cohesion: 0.05
Nodes (36): default_field_map(), _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream(), _import_episode(), import_lerobot() (+28 more)

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.18
Nodes (11): fake_arm_steps(), record(), test_c01_offline_record_and_move_archive(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts(), test_rollout_requires_policy() (+3 more)

### Community 10 - "load"
Cohesion: 0.23
Nodes (5): latest(), list_snapshots(), load(), revert(), _snap_dir()

### Community 11 - "Snapshot verification and diff"
Cohesion: 0.17
Nodes (6): diff(), require_available(), Snapshot, SnapshotUnavailable, _any_schema(), _build_index()

### Community 12 - "TrainingRun"
Cohesion: 0.18
Nodes (3): _ckpt(), RunError, TrainingRun

### Community 13 - "sync.py"
Cohesion: 0.06
Nodes (23): Http, _json(), SyncClient, SyncReport, Transient, client(), Fake, make_handler() (+15 more)

### Community 14 - "rlds.py"
Cohesion: 0.10
Nodes (22): default_field_map(), find_dataset_dir(), _flatten_features(), _flatten_values(), _import_episode(), import_rlds(), is_rlds_dir(), _plain() (+14 more)

### Community 16 - "SchemaError"
Cohesion: 0.11
Nodes (9): schema_from_map(), _spec(), schema_from_lerobot(), _spec_for(), _spec(), FieldSpec, infer_from_gym_spaces(), spec() (+1 more)

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.23
Nodes (7): greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails()

### Community 18 - "EpochView"
Cohesion: 0.13
Nodes (6): Batch, collate_numpy(), collate_torch(), EpochView, gen(), _Index

### Community 19 - "Dataset"
Cohesion: 0.05
Nodes (43): Dataset, Episode, _order(), Admission, admit(), _append(), decide(), _decisions_dir() (+35 more)

### Community 20 - "Layout"
Cohesion: 0.11
Nodes (5): EpisodeCheck, Issue, recover_incomplete(), Layout, read_manifest()

### Community 21 - "SourceSchema"
Cohesion: 0.17
Nodes (5): base_meta(), _archive_bytes(), SourceSchema, save_schema(), new_id()

### Community 25 - "rlds.py"
Cohesion: 0.12
Nodes (14): check_time(), coerce_or_issue(), content_hash(), episode_id_for(), features_hash(), ImportIssue, ImportReport, remember_field_map() (+6 more)

### Community 30 - "write_imported_episode"
Cohesion: 0.15
Nodes (6): write_imported_episode(), _approx_row_bytes(), Journal, PartInfo, PartWriter, write_manifest()

### Community 31 - "main"
Cohesion: 0.31
Nodes (8): main(), test_doctor_runs(), test_not_an_archive(), test_scan_and_verify(), test_verify_flags_tampering(), test_cli_scan_import_export(), test_cli_review_publish_snapshots(), test_cli()

### Community 32 - "test_auto.py"
Cohesion: 0.27
Nodes (9): fake_disk(), run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_reserved_space_is_not_counted_as_used(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two() (+1 more)

### Community 34 - "training.py"
Cohesion: 0.11
Nodes (9): epoch_order(), _expand(), _get(), parse_sample_id(), _ranges(), _rollback_cuts(), _rolled_back(), sample_id() (+1 more)

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 223 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `lerobot.py`, `training.py`, `Command line interface`, `M2 acceptance tests (C05-C07, C10)`, `hdf5.py`, `import_lerobot`, `load`, `Snapshot verification and diff`, `TrainingRun`, `Layout`, `SourceSchema`?**
  _High betweenness centrality (0.081) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `SourceSchema`) actually correct?**
  _`Dataset` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `lerobot.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11738648947951273 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `lerobot.py`, `numpy`, `training.py`, `import_lerobot`, `Snapshot verification and diff`, `rlds.py`, `SchemaError`, `Gymnasium wrapper tests`, `EpochView`, `Dataset`, `rlds.py`, `write_imported_episode`?**
  _High betweenness centrality (0.069) - this node is a cross-community bridge._
- **Are the 13 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 13 INFERRED edges - model-reasoned connections that need verification._
- **Should `Recorder` be split into smaller, more focused modules?**
  _Cohesion score 0.07130333138515488 - nodes in this community are weakly interconnected._