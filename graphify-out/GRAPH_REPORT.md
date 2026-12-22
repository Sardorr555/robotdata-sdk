# Graph Report - robotdata-sdk  (2026-12-22)

## Corpus Check
- 46 files · ~36,288 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 852 nodes · 2616 edges · 39 communities (31 shown, 8 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 254 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `cc545bd0`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- lerobot.py
- hdf5.py
- SourceSchema
- Recorder
- Command line interface
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- rlds.py
- import_lerobot
- Recorder acceptance tests (C01, C02, C08)
- Dataset
- Snapshot verification and diff
- TrainingRun
- sync.py
- .check_episode
- training.py
- .from_dict
- Gymnasium wrapper tests
- pytest
- Any
- Layout
- main
- c01_offline.py
- snapshots.py
- import_rlds
- Project root
- quality.py
- LeRobotSource
- publish
- export_lerobot
- test_auto.py
- test_c03.py
- ImportReport
- _import_episode
- make_rlds_fixture.py
- ExportError
- test_smoke.py

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 58 edges
2. `SourceSchema` - 43 edges
3. `Layout` - 39 edges
4. `import_lerobot()` - 39 edges
5. `export_lerobot()` - 38 edges
6. `import_rlds()` - 37 edges
7. `import_hdf5()` - 35 edges
8. `Recorder` - 34 edges
9. `record()` - 29 edges
10. `read_json()` - 29 edges

## Surprising Connections (you probably didn't know these)
- `test_finds_dataset_and_structure()` --calls--> `RLDSSource`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes()` --calls--> `import_rlds()`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_core_never_opens_sockets()` --calls--> `main()`  [INFERRED]
  tests/test_c01.py → src/robotdata_sdk/cli/__init__.py
- `test_cli_unimplemented_commands_say_so()` --calls--> `main()`  [EXTRACTED]
  tests/test_smoke.py → src/robotdata_sdk/cli/__init__.py
- `test_diff_and_revert()` --calls--> `history()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/snapshots.py

## Import Cycles
- None detected.

## Communities (39 total, 8 thin omitted)

### Community 0 - "lerobot.py"
Cohesion: 0.13
Nodes (11): features_hash(), remember_field_map(), revision_hash(), atomic_write_bytes(), atomic_write_json(), canonical_json(), fsync_dir(), new_id() (+3 more)

### Community 1 - "hdf5.py"
Cohesion: 0.12
Nodes (21): default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, import_hdf5(), _natural_key(), _plain(), signature() (+13 more)

### Community 2 - "SourceSchema"
Cohesion: 0.17
Nodes (7): base_meta(), check_time(), coerce_or_issue(), _import_file(), _archive_bytes(), SourceSchema, save_schema()

### Community 3 - "Recorder"
Cohesion: 0.07
Nodes (10): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, RecorderStatus (+2 more)

### Community 4 - "Command line interface"
Cohesion: 0.17
Nodes (19): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_publish() (+11 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.18
Nodes (27): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+19 more)

### Community 6 - "CI workflow"
Cohesion: 0.08
Nodes (33): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, jobs, c01-offline-wheel, lerobot-reference, oldest-deps (+25 more)

### Community 7 - "rlds.py"
Cohesion: 0.14
Nodes (15): content_hash(), episode_id_for(), default_field_map(), find_dataset_dir(), _flatten_features(), _flatten_values(), _import_episode(), import_rlds() (+7 more)

### Community 8 - "import_lerobot"
Cohesion: 0.14
Nodes (18): import_lerobot(), _write_tasks(), rewrite_data(), test_changed_video_quarantines_episode(), test_defective_episodes_are_reported_and_good_ones_imported(), test_export_gym_recording_drops_only_final_observation(), test_export_refuses_existing_folder(), test_export_round_trip_equals_source() (+10 more)

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.19
Nodes (9): fake_arm_steps(), test_clock_running_backwards_is_excluded(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts(), test_rollout_requires_policy(), test_try_log_latency_p99() (+1 more)

### Community 10 - "Dataset"
Cohesion: 0.16
Nodes (10): Dataset, EpisodeCheck, Issue, latest(), list_snapshots(), load(), revert(), _set_latest() (+2 more)

### Community 11 - "Snapshot verification and diff"
Cohesion: 0.24
Nodes (4): diff(), require_available(), Snapshot, verify()

### Community 12 - "TrainingRun"
Cohesion: 0.06
Nodes (15): Batch, _ckpt(), collate_numpy(), collate_torch(), EpochView, gen(), _get(), _Index (+7 more)

### Community 13 - "sync.py"
Cohesion: 0.05
Nodes (25): cmd_sync(), Http, _json(), SyncClient, SyncConflict, SyncReport, Transient, epoch_order() (+17 more)

### Community 15 - "training.py"
Cohesion: 0.16
Nodes (7): mask_hash(), PublishError, SnapshotUnavailable, _any_schema(), _build_index(), _expand(), sample_id()

### Community 16 - ".from_dict"
Cohesion: 0.18
Nodes (8): arm_schema(), test_schema_file_persisted(), test_bad_schema(), test_coerce_copies_input(), test_missing_action_stays_missing(), test_rejects_nan_and_wrong_shape(), test_schema_hash_changes_with_units(), test_schema_hash_is_stable_and_order_independent()

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.26
Nodes (7): greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails()

### Community 18 - "pytest"
Cohesion: 0.15
Nodes (11): src(), by_file(), test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes(), test_export_skips_excluded(), test_finds_dataset_and_structure(), test_import_semantics(), test_keep_last_action_is_a_new_revision(), test_needs_fps_and_image_decision() (+3 more)

### Community 19 - "Any"
Cohesion: 0.16
Nodes (7): admit(), episode_facts(), EpisodeFacts, Interval, intervention_rows(), interventions(), target_mask()

### Community 20 - "Layout"
Cohesion: 0.11
Nodes (8): write_imported_episode(), recover_incomplete(), _approx_row_bytes(), Layout, PartInfo, PartWriter, read_manifest(), write_manifest()

### Community 21 - "main"
Cohesion: 0.24
Nodes (11): main(), test_doctor_runs(), test_not_an_archive(), test_scan_and_verify(), test_verify_flags_tampering(), test_cli_scan_import_export(), test_cli_review_publish_snapshots(), record() (+3 more)

### Community 23 - "snapshots.py"
Cohesion: 0.20
Nodes (8): Admission, build_rows(), _choose_schema(), _Lock, make_row(), _row_for(), _sort_key(), sort_rows()

### Community 25 - "import_rlds"
Cohesion: 0.10
Nodes (10): resolve_field_map(), schema_from_map(), _spec(), _hf_type(), schema_from_lerobot(), _spec_for(), FieldSpec, infer_from_gym_spaces() (+2 more)

### Community 28 - "quality.py"
Cohesion: 0.14
Nodes (13): _append(), decide(), _decisions_dir(), evaluate(), _evaluate_one(), group_splits(), last_decision(), local_author() (+5 more)

### Community 29 - "LeRobotSource"
Cohesion: 0.18
Nodes (4): LeRobotFormatError, LeRobotSource, _verify_export(), test_fixture_shape_matches_c03_requirements()

### Community 30 - "publish"
Cohesion: 0.18
Nodes (8): load_rule(), Rule, save_rule(), composition_hash(), publish(), PublishResult, snapshot_id_for(), snapshot_manifest()

### Community 31 - "export_lerobot"
Cohesion: 0.24
Nodes (8): default_field_map(), _episode_end(), export_lerobot(), ExportReport, _find_stream(), _import_record(), _jsonable(), _stats()

### Community 32 - "test_auto.py"
Cohesion: 0.31
Nodes (8): run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_quota_warns_stops_records_loss_and_resumes(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two(), test_stream_end_is_visible()

### Community 33 - "test_c03.py"
Cohesion: 0.31
Nodes (4): hdf5_two_good_one_broken(), lerobot_two_good_one_broken(), run_all(), test_c03()

### Community 34 - "ImportReport"
Cohesion: 0.36
Nodes (3): ImportIssue, ImportReport, save_import_record()

### Community 35 - "_import_episode"
Cohesion: 0.22
Nodes (3): _import_episode(), _table_arrays(), Journal

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 221 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **8 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `lerobot.py`, `hdf5.py`, `SourceSchema`, `Command line interface`, `M2 acceptance tests (C05-C07, C10)`, `Snapshot verification and diff`, `TrainingRun`, `.check_episode`, `training.py`, `Layout`, `snapshots.py`, `quality.py`, `publish`, `export_lerobot`?**
  _High betweenness centrality (0.081) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `SourceSchema`) actually correct?**
  _`Dataset` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `lerobot.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1329268292682927 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `lerobot.py`, `_import_episode`, `Recorder`, `rlds.py`, `Recorder acceptance tests (C01, C02, C08)`, `Dataset`, `TrainingRun`, `sync.py`, `training.py`, `.from_dict`, `Layout`, `import_rlds`, `LeRobotSource`?**
  _High betweenness centrality (0.078) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `hdf5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.12121212121212122 - nodes in this community are weakly interconnected._