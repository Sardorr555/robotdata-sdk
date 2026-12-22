# Graph Report - robotdata-sdk  (2026-12-22)

## Corpus Check
- 52 files · ~42,422 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 1022 nodes · 3090 edges · 40 communities (31 shown, 9 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 337 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `b4c4adf4`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- snapshots.py
- RemoteDataset
- Episode
- Recorder
- Command line interface
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- hdf5.py
- json
- Recorder acceptance tests (C01, C02, C08)
- lerobot.py
- Snapshot verification and diff
- TrainingRun
- sync.py
- rlds.py
- quality.py
- SchemaError
- Gymnasium wrapper tests
- RemoteRun
- _import_episode
- Layout
- SourceSchema
- Dataset
- Reporter
- rlds.py
- Project root
- sys
- test_hdf5.py
- write_imported_episode
- publish
- test_auto.py
- test_rlds.py
- snapshots.py
- Transient
- test_remote.py
- shutil
- .from_dict
- SnapshotUnavailable

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 64 edges
2. `SourceSchema` - 46 edges
3. `Layout` - 41 edges
4. `import_lerobot()` - 39 edges
5. `RemoteDataset` - 38 edges
6. `read_json()` - 38 edges
7. `export_lerobot()` - 38 edges
8. `import_rlds()` - 37 edges
9. `Snapshot` - 35 edges
10. `import_hdf5()` - 35 edges

## Surprising Connections (you probably didn't know these)
- `test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes()` --calls--> `import_rlds()`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_cli_unimplemented_commands_say_so()` --calls--> `main()`  [INFERRED]
  tests/test_smoke.py → src/robotdata_sdk/cli/__init__.py
- `run_all()` --calls--> `import_hdf5()`  [INFERRED]
  tests/test_c03.py → src/robotdata_sdk/adapters/hdf5.py
- `run_all()` --calls--> `import_lerobot()`  [INFERRED]
  tests/test_c03.py → src/robotdata_sdk/adapters/lerobot.py
- `run_all()` --calls--> `import_rlds()`  [INFERRED]
  tests/test_c03.py → src/robotdata_sdk/adapters/rlds.py

## Import Cycles
- None detected.

## Communities (40 total, 9 thin omitted)

### Community 0 - "snapshots.py"
Cohesion: 0.10
Nodes (12): _archive_bytes(), _set_latest(), _cut_torn_line(), epoch_order(), atomic_write_bytes(), atomic_write_json(), canonical_json(), fsync_dir() (+4 more)

### Community 3 - "Recorder"
Cohesion: 0.06
Nodes (12): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, RecorderStatus (+4 more)

### Community 4 - "Command line interface"
Cohesion: 0.13
Nodes (23): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_publish() (+15 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.13
Nodes (32): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+24 more)

### Community 6 - "CI workflow"
Cohesion: 0.08
Nodes (37): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, os, python, jobs, c01-offline-wheel (+29 more)

### Community 7 - "hdf5.py"
Cohesion: 0.14
Nodes (14): check_time(), content_hash(), default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, _import_file(), import_hdf5() (+6 more)

### Community 8 - "json"
Cohesion: 0.14
Nodes (18): import_lerobot(), _write_tasks(), rewrite_data(), test_changed_video_quarantines_episode(), test_defective_episodes_are_reported_and_good_ones_imported(), test_export_gym_recording_drops_only_final_observation(), test_export_refuses_existing_folder(), test_export_round_trip_equals_source() (+10 more)

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.12
Nodes (20): main(), fake_arm_steps(), test_doctor_runs(), test_not_an_archive(), test_scan_and_verify(), test_verify_flags_tampering(), test_cli_scan_import_export(), test_cli_review_publish_snapshots() (+12 more)

### Community 10 - "lerobot.py"
Cohesion: 0.15
Nodes (13): default_field_map(), _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream(), _hf_type(), _import_record() (+5 more)

### Community 11 - "Snapshot verification and diff"
Cohesion: 0.24
Nodes (4): diff(), Snapshot, _any_schema(), _build_index()

### Community 12 - "TrainingRun"
Cohesion: 0.05
Nodes (17): Batch, _ckpt(), collate_numpy(), collate_torch(), EpochView, gen(), _expand(), _get() (+9 more)

### Community 13 - "sync.py"
Cohesion: 0.07
Nodes (25): cmd_sync(), show(), Http, _json(), SyncClient, SyncConflict, SyncReport, client() (+17 more)

### Community 14 - "rlds.py"
Cohesion: 0.13
Nodes (17): episode_id_for(), default_field_map(), find_dataset_dir(), _flatten_features(), _flatten_values(), _import_episode(), import_rlds(), is_rlds_dir() (+9 more)

### Community 15 - "quality.py"
Cohesion: 0.12
Nodes (14): admit(), _append(), _decisions_dir(), episode_facts(), EpisodeFacts, _evaluate_one(), Interval, intervention_rows() (+6 more)

### Community 16 - "SchemaError"
Cohesion: 0.14
Nodes (4): coerce_or_issue(), schema_from_map(), FieldSpec, SchemaError

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.20
Nodes (8): greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails(), test_clock_running_backwards_is_excluded()

### Community 19 - "_import_episode"
Cohesion: 0.16
Nodes (5): _import_episode(), LeRobotFormatError, LeRobotSource, _table_arrays(), test_fixture_shape_matches_c03_requirements()

### Community 20 - "Layout"
Cohesion: 0.07
Nodes (9): EpisodeCheck, Issue, recover_incomplete(), _key(), _approx_row_bytes(), Layout, PartInfo, read_manifest() (+1 more)

### Community 21 - "SourceSchema"
Cohesion: 0.29
Nodes (3): base_meta(), SourceSchema, save_schema()

### Community 22 - "Dataset"
Cohesion: 0.11
Nodes (10): Dataset, decide(), local_author(), revoke(), latest(), list_snapshots(), load(), _Lock (+2 more)

### Community 25 - "rlds.py"
Cohesion: 0.20
Nodes (7): features_hash(), ImportIssue, ImportReport, remember_field_map(), resolve_field_map(), revision_hash(), save_import_record()

### Community 28 - "sys"
Cohesion: 0.07
Nodes (9): flat(), main(), TinyRlds, name, on, pull_request, push, branches (+1 more)

### Community 29 - "test_hdf5.py"
Cohesion: 0.29
Nodes (11): make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order(), test_reimport_is_idempotent() (+3 more)

### Community 31 - "publish"
Cohesion: 0.09
Nodes (22): runs-on, steps, jobs, build, publish, name, on, release (+14 more)

### Community 32 - "test_auto.py"
Cohesion: 0.24
Nodes (9): fake_disk(), run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_reserved_space_is_not_counted_as_used(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two() (+1 more)

### Community 33 - "test_rlds.py"
Cohesion: 0.16
Nodes (9): by_file(), test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes(), test_export_skips_excluded(), test_import_semantics(), test_keep_last_action_is_a_new_revision(), test_needs_fps_and_image_decision(), test_reimport_no_duplicates(), test_values_match_tfds() (+1 more)

### Community 34 - "snapshots.py"
Cohesion: 0.12
Nodes (22): Admission, evaluate(), group_splits(), mask_hash(), pin_splits(), pinned_splits(), revoked_ids(), build_rows() (+14 more)

### Community 36 - "test_remote.py"
Cohesion: 0.29
Nodes (8): connect(), _nothing(), test_key_is_required_and_https_outside(), test_known_revocation_holds_offline(), test_offline_start_uses_only_a_complete_copy(), test_refused_report_never_stops_training(), test_same_samples_and_order_as_a_local_run(), test_server_cannot_write_outside_the_cache()

### Community 37 - "shutil"
Cohesion: 0.21
Nodes (5): hdf5_two_good_one_broken(), lerobot_two_good_one_broken(), run_all(), test_c03(), src()

### Community 38 - ".from_dict"
Cohesion: 0.18
Nodes (10): arm_schema(), test_velocity_field_and_calibration(), test_older_schema_of_a_source_is_used_for_its_episodes(), rec(), test_bad_schema(), test_coerce_copies_input(), test_missing_action_stays_missing(), test_rejects_nan_and_wrong_shape() (+2 more)

### Community 39 - "SnapshotUnavailable"
Cohesion: 0.14
Nodes (6): cmd_pull(), get(), _retry(), ServerError, SnapshotUnavailable, Transient

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 275 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **9 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `jobs` connect `CI workflow` to `sys`?**
  _High betweenness centrality (0.071) - this node is a cross-community bridge._
- **Are the 29 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `_open()`) actually correct?**
  _`Dataset` has 29 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `snapshots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10102843315184513 - nodes in this community are weakly interconnected._
- **Why does `Dataset` connect `Dataset` to `snapshots.py`, `RemoteDataset`, `Episode`, `snapshots.py`, `Command line interface`, `M2 acceptance tests (C05-C07, C10)`, `Transient`, `hdf5.py`, `lerobot.py`, `Snapshot verification and diff`, `TrainingRun`, `quality.py`, `Layout`, `SourceSchema`?**
  _High betweenness centrality (0.065) - this node is a cross-community bridge._
- **Are the 15 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 15 INFERRED edges - model-reasoned connections that need verification._
- **Should `Recorder` be split into smaller, more focused modules?**
  _Cohesion score 0.05794556628621598 - nodes in this community are weakly interconnected._