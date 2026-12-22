# Graph Report - robotdata-sdk  (2026-12-22)

## Corpus Check
- 46 files · ~36,540 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 857 nodes · 2627 edges · 40 communities (30 shown, 10 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 255 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `384c3a62`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- lerobot.py
- test_hdf5.py
- import_lerobot
- Recorder
- Command line interface
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- hdf5.py
- _import_episode
- Recorder acceptance tests (C01, C02, C08)
- Dataset
- Snapshot verification and diff
- TrainingRun
- sync.py
- rlds.py
- import_rlds
- SchemaError
- Gymnasium wrapper tests
- EpochView
- quality.py
- Layout
- SourceSchema
- shutil
- snapshots.py
- ImportReport
- Project root
- sys
- export_lerobot
- utc_now_iso
- main
- test_auto.py
- SampleReader
- Any
- make_rlds_fixture.py
- robotdata_sdk/__init__.py
- RunError
- Any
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
9. `read_json()` - 30 edges
10. `record()` - 30 edges

## Surprising Connections (you probably didn't know these)
- `test_fixture_shape_matches_c03_requirements()` --calls--> `LeRobotSource`  [INFERRED]
  tests/test_lerobot.py → src/robotdata_sdk/adapters/lerobot.py
- `test_cli_once()` --calls--> `main()`  [INFERRED]
  tests/test_sync.py → src/robotdata_sdk/cli/__init__.py
- `test_segments_share_session_and_stay_in_review()` --calls--> `SegmentProfile`  [INFERRED]
  tests/test_auto.py → src/robotdata_sdk/auto.py
- `test_finds_dataset_and_structure()` --calls--> `RLDSSource`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_c03()` --calls--> `LeRobotSource`  [INFERRED]
  tests/test_c03.py → src/robotdata_sdk/adapters/lerobot.py

## Import Cycles
- None detected.

## Communities (40 total, 10 thin omitted)

### Community 0 - "lerobot.py"
Cohesion: 0.10
Nodes (11): _hf_type(), _import_record(), _archive_bytes(), Journal, epoch_order(), atomic_write_bytes(), atomic_write_json(), fsync_dir() (+3 more)

### Community 1 - "test_hdf5.py"
Cohesion: 0.29
Nodes (12): import_hdf5(), make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order() (+4 more)

### Community 2 - "import_lerobot"
Cohesion: 0.14
Nodes (17): import_lerobot(), rewrite_data(), test_changed_video_quarantines_episode(), test_defective_episodes_are_reported_and_good_ones_imported(), test_export_gym_recording_drops_only_final_observation(), test_export_round_trip_equals_source(), test_fixture_shape_matches_c03_requirements(), test_import_values_match_source() (+9 more)

### Community 3 - "Recorder"
Cohesion: 0.07
Nodes (9): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, monotonic_ns() (+1 more)

### Community 4 - "Command line interface"
Cohesion: 0.16
Nodes (21): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_publish() (+13 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.16
Nodes (28): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+20 more)

### Community 6 - "CI workflow"
Cohesion: 0.08
Nodes (33): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, jobs, c01-offline-wheel, lerobot-reference, oldest-deps (+25 more)

### Community 7 - "hdf5.py"
Cohesion: 0.13
Nodes (14): check_time(), content_hash(), episode_id_for(), default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, _import_file() (+6 more)

### Community 8 - "_import_episode"
Cohesion: 0.13
Nodes (8): default_field_map(), _import_episode(), _jsonable(), LeRobotFormatError, LeRobotSource, _stats(), _table_arrays(), _verify_export()

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.18
Nodes (10): fake_arm_steps(), test_clock_running_backwards_is_excluded(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts(), test_rollout_requires_policy(), test_schema_file_persisted() (+2 more)

### Community 10 - "Dataset"
Cohesion: 0.10
Nodes (15): Dataset, decide(), local_author(), pin_splits(), revoke(), _choose_schema(), latest(), list_snapshots() (+7 more)

### Community 11 - "Snapshot verification and diff"
Cohesion: 0.17
Nodes (6): diff(), require_available(), Snapshot, verify(), _any_schema(), _build_index()

### Community 12 - "TrainingRun"
Cohesion: 0.21
Nodes (3): parse_sample_id(), _ranges(), TrainingRun

### Community 13 - "sync.py"
Cohesion: 0.06
Nodes (23): Http, _json(), SyncClient, SyncReport, Transient, client(), Fake, make_handler() (+15 more)

### Community 14 - "rlds.py"
Cohesion: 0.15
Nodes (12): write_imported_episode(), default_field_map(), find_dataset_dir(), _flatten_features(), _flatten_values(), _import_episode(), is_rlds_dir(), _plain() (+4 more)

### Community 15 - "import_rlds"
Cohesion: 0.20
Nodes (12): import_rlds(), RLDSSource, by_file(), test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes(), test_export_skips_excluded(), test_finds_dataset_and_structure(), test_import_semantics(), test_keep_last_action_is_a_new_revision() (+4 more)

### Community 16 - "SchemaError"
Cohesion: 0.11
Nodes (8): coerce_or_issue(), schema_from_map(), schema_from_lerobot(), _spec_for(), FieldSpec, infer_from_gym_spaces(), spec(), SchemaError

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.14
Nodes (14): arm_schema(), greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails() (+6 more)

### Community 18 - "EpochView"
Cohesion: 0.16
Nodes (5): Batch, collate_numpy(), collate_torch(), EpochView, gen()

### Community 19 - "quality.py"
Cohesion: 0.12
Nodes (14): admit(), _append(), _decisions_dir(), episode_facts(), EpisodeFacts, _evaluate_one(), Interval, intervention_rows() (+6 more)

### Community 20 - "Layout"
Cohesion: 0.09
Nodes (7): Episode, EpisodeCheck, Issue, _order(), recover_incomplete(), Layout, read_manifest()

### Community 21 - "SourceSchema"
Cohesion: 0.25
Nodes (4): base_meta(), SourceSchema, PartWriter, save_schema()

### Community 22 - "shutil"
Cohesion: 0.16
Nodes (5): hdf5_two_good_one_broken(), lerobot_two_good_one_broken(), run_all(), test_c03(), src()

### Community 23 - "snapshots.py"
Cohesion: 0.16
Nodes (15): Admission, evaluate(), group_splits(), mask_hash(), pinned_splits(), revoked_ids(), build_rows(), make_row() (+7 more)

### Community 25 - "ImportReport"
Cohesion: 0.22
Nodes (6): features_hash(), ImportIssue, ImportReport, remember_field_map(), resolve_field_map(), save_import_record()

### Community 29 - "export_lerobot"
Cohesion: 0.17
Nodes (7): _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream(), _write_tasks(), test_export_refuses_existing_folder()

### Community 30 - "utc_now_iso"
Cohesion: 0.20
Nodes (7): revision_hash(), composition_hash(), PartInfo, write_manifest(), canonical_json(), sha256_bytes(), utc_now_iso()

### Community 31 - "main"
Cohesion: 0.24
Nodes (11): main(), test_doctor_runs(), test_not_an_archive(), test_scan_and_verify(), test_verify_flags_tampering(), test_cli_scan_import_export(), test_cli_review_publish_snapshots(), record() (+3 more)

### Community 32 - "test_auto.py"
Cohesion: 0.31
Nodes (8): run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_quota_warns_stops_records_loss_and_resumes(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two(), test_stream_end_is_visible()

### Community 34 - "Any"
Cohesion: 0.21
Nodes (5): _expand(), _get(), _rollback_cuts(), _rolled_back(), sample_id()

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 223 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `lerobot.py`, `Command line interface`, `M2 acceptance tests (C05-C07, C10)`, `robotdata_sdk/__init__.py`, `hdf5.py`, `Snapshot verification and diff`, `TrainingRun`, `quality.py`, `Layout`, `SourceSchema`, `snapshots.py`, `export_lerobot`?**
  _High betweenness centrality (0.081) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `SourceSchema`) actually correct?**
  _`Dataset` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `lerobot.py` be split into smaller, more focused modules?**
  _Cohesion score 0.09774436090225563 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `lerobot.py`, `SampleReader`, `Recorder`, `robotdata_sdk/__init__.py`, `hdf5.py`, `_import_episode`, `Recorder acceptance tests (C01, C02, C08)`, `Dataset`, `Snapshot verification and diff`, `rlds.py`, `SchemaError`, `Gymnasium wrapper tests`, `Layout`?**
  _High betweenness centrality (0.078) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `import_lerobot` be split into smaller, more focused modules?**
  _Cohesion score 0.13666666666666666 - nodes in this community are weakly interconnected._