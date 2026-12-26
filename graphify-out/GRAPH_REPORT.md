# Graph Report - robotdata-sdk  (2026-12-26)

## Corpus Check
- 58 files · ~54,966 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 1250 nodes · 3871 edges · 57 communities (43 shown, 14 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 424 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `45a7ae63`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- snapshots.py
- RemoteDataset
- Journal
- Recorder
- cli/__init__.py
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- hdf5.py
- _import_episode
- Recorder acceptance tests (C01, C02, C08)
- robotdata_sdk/__init__.py
- test_video.py
- TrainingRun
- SyncClient
- rlds.py
- lerobot.py
- FieldSpec
- Gymnasium wrapper tests
- RunError
- import_lerobot
- Layout
- SourceSchema
- Snapshot
- Reporter
- common.py
- Project root
- sys
- build
- Episode
- publish
- Transient
- test_agent_server.py
- quality.py
- SnapshotUnavailable
- test_remote.py
- Dataset
- numpy
- test_sync.py
- import_rlds
- make_rlds_fixture.py
- train_remote.py
- CameraWriter
- utc_now_iso
- CameraView
- ndarray
- shutil
- make_handler
- write_episode_video
- SchemaError
- _FileView
- cameras
- Http
- _RecordedView
- Mp4Writer

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 70 edges
2. `SourceSchema` - 51 edges
3. `Layout` - 50 edges
4. `import_lerobot()` - 44 edges
5. `export_lerobot()` - 43 edges
6. `Recorder` - 42 edges
7. `read_json()` - 41 edges
8. `record()` - 41 edges
9. `import_rlds()` - 39 edges
10. `import_hdf5()` - 38 edges

## Surprising Connections (you probably didn't know these)
- `test_rejects_old_versions()` --uses--> `LeRobotFormatError`  [INFERRED]
  tests/test_lerobot.py → src/robotdata_sdk/adapters/lerobot.py
- `test_c03()` --uses--> `LeRobotSource`  [INFERRED]
  tests/test_c03.py → src/robotdata_sdk/adapters/lerobot.py
- `test_rejects_old_versions()` --uses--> `LeRobotSource`  [INFERRED]
  tests/test_lerobot.py → src/robotdata_sdk/adapters/lerobot.py
- `test_export_gym_recording_drops_only_final_observation()` --uses--> `ExportError`  [INFERRED]
  tests/test_lerobot.py → src/robotdata_sdk/adapters/lerobot.py
- `test_export_to_lerobot()` --uses--> `ExportError`  [INFERRED]
  tests/test_video.py → src/robotdata_sdk/adapters/lerobot.py

## Import Cycles
- None detected.

## Communities (57 total, 14 thin omitted)

### Community 0 - "snapshots.py"
Cohesion: 0.10
Nodes (10): is_video_stream(), PartInfo, epoch_order(), atomic_write_bytes(), atomic_write_json(), canonical_json(), fsync_dir(), read_json() (+2 more)

### Community 2 - "Journal"
Cohesion: 0.14
Nodes (6): write_imported_episode(), finish(), _approx_row_bytes(), Journal, PartWriter, write_manifest()

### Community 3 - "Recorder"
Cohesion: 0.05
Nodes (21): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, infer_from_gym_spaces() (+13 more)

### Community 4 - "cli/__init__.py"
Cohesion: 0.06
Nodes (37): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_mcp() (+29 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.13
Nodes (31): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+23 more)

### Community 6 - "CI workflow"
Cohesion: 0.07
Nodes (42): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, os, python, jobs, c01-offline-wheel (+34 more)

### Community 7 - "hdf5.py"
Cohesion: 0.14
Nodes (15): revision_hash(), schema_from_map(), default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, _import_file(), import_hdf5() (+7 more)

### Community 8 - "_import_episode"
Cohesion: 0.15
Nodes (6): _import_episode(), LeRobotFormatError, LeRobotSource, _table_arrays(), _verify_export(), test_fixture_shape_matches_c03_requirements()

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.13
Nodes (17): fake_arm_steps(), test_review_and_publish(), test_velocity_field_and_calibration(), record(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts() (+9 more)

### Community 10 - "robotdata_sdk/__init__.py"
Cohesion: 0.18
Nodes (3): RecorderStatus, PublishError, SnapshotUnavailable

### Community 11 - "test_video.py"
Cohesion: 0.14
Nodes (20): test_c01_offline_record_and_move_archive(), image(), number(), record(), step(), test_attempts_in_one_foreign_file_do_not_mix(), test_auto_boundaries_keep_the_frames_before_the_start(), test_bad_frames_are_refused() (+12 more)

### Community 12 - "TrainingRun"
Cohesion: 0.05
Nodes (17): Batch, _ckpt(), collate_numpy(), collate_torch(), EpochView, gen(), _expand(), _get() (+9 more)

### Community 13 - "SyncClient"
Cohesion: 0.19
Nodes (3): cmd_sync(), SyncClient, SyncReport

### Community 14 - "rlds.py"
Cohesion: 0.14
Nodes (15): episode_id_for(), default_field_map(), find_dataset_dir(), _flatten_features(), _flatten_values(), _import_episode(), is_rlds_dir(), _plain() (+7 more)

### Community 15 - "lerobot.py"
Cohesion: 0.14
Nodes (14): _camera_key(), default_field_map(), _encode_cameras(), _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream() (+6 more)

### Community 16 - "FieldSpec"
Cohesion: 0.21
Nodes (3): schema_from_lerobot(), _spec_for(), FieldSpec

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.16
Nodes (11): arm_schema(), greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails() (+3 more)

### Community 19 - "import_lerobot"
Cohesion: 0.14
Nodes (16): import_lerobot(), rewrite_data(), test_changed_video_quarantines_episode(), test_defective_episodes_are_reported_and_good_ones_imported(), test_export_gym_recording_drops_only_final_observation(), test_export_round_trip_equals_source(), test_import_values_match_source(), test_moved_copy_is_still_a_duplicate() (+8 more)

### Community 20 - "Layout"
Cohesion: 0.16
Nodes (5): _archive_bytes(), recover_incomplete(), _key(), Layout, _archive_files()

### Community 21 - "SourceSchema"
Cohesion: 0.27
Nodes (3): SourceSchema, save_schema(), test_import_joins_a_dataset_with_the_same_signals()

### Community 22 - "Snapshot"
Cohesion: 0.24
Nodes (4): diff(), Snapshot, _any_schema(), _build_index()

### Community 25 - "common.py"
Cohesion: 0.15
Nodes (10): base_meta(), check_time(), coerce_or_issue(), content_hash(), features_hash(), ImportIssue, ImportReport, remember_field_map() (+2 more)

### Community 29 - "build"
Cohesion: 0.14
Nodes (28): build(), archives(), cli(), compare_versions(), copy_from_server(), decide_episode(), episode(), export_lerobot() (+20 more)

### Community 30 - "Episode"
Cohesion: 0.12
Nodes (5): Episode, EpisodeCheck, Issue, _order(), read_manifest()

### Community 31 - "publish"
Cohesion: 0.09
Nodes (22): runs-on, steps, jobs, build, publish, name, on, release (+14 more)

### Community 32 - "Transient"
Cohesion: 0.12
Nodes (7): _json(), SyncConflict, Transient, FakeTeam, patch(), FakeServer, test_blocks_arrive_whole_when_answers_are_lost()

### Community 33 - "test_agent_server.py"
Cohesion: 0.19
Nodes (7): session(), main(), test_an_ai_sees_the_cameras(), test_export_and_import_back(), job(), test_server_only_if_the_person_named_it(), test_cli_says_what_to_do()

### Community 34 - "quality.py"
Cohesion: 0.09
Nodes (21): Admission, admit(), _append(), camera_facts(), decide(), _decisions_dir(), episode_facts(), EpisodeFacts (+13 more)

### Community 35 - "SnapshotUnavailable"
Cohesion: 0.27
Nodes (3): get(), _retry(), ServerError

### Community 36 - "test_remote.py"
Cohesion: 0.19
Nodes (14): connect(), _nothing(), team(), test_crash_before_the_first_checkpoint_starts_over(), test_known_revocation_holds_offline(), test_offline_start_uses_only_a_complete_copy(), test_older_schema_of_a_source_is_used_for_its_episodes(), test_refused_report_never_stops_training() (+6 more)

### Community 37 - "Dataset"
Cohesion: 0.12
Nodes (22): Dataset, pin_splits(), pinned_splits(), revoked_ids(), build_rows(), _choose_schema(), latest(), list_snapshots() (+14 more)

### Community 38 - "numpy"
Cohesion: 0.26
Nodes (11): make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order(), test_reimport_is_idempotent() (+3 more)

### Community 39 - "test_sync.py"
Cohesion: 0.33
Nodes (9): client(), record(), test_cli_once(), test_conflict_stops_only_that_episode(), test_delivers_everything_once(), test_outage_backs_off_randomly_and_keeps_data(), test_restart_reconciles_with_server(), test_retry_after_is_honoured() (+1 more)

### Community 40 - "import_rlds"
Cohesion: 0.26
Nodes (9): import_rlds(), by_file(), test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes(), test_export_skips_excluded(), test_import_semantics(), test_keep_last_action_is_a_new_revision(), test_needs_fps_and_image_decision(), test_reimport_no_duplicates() (+1 more)

### Community 42 - "train_remote.py"
Cohesion: 0.21
Nodes (3): flat(), main(), test_key_is_required_and_https_outside()

### Community 44 - "utc_now_iso"
Cohesion: 0.21
Nodes (8): load_rule(), Rule, save_rule(), composition_hash(), snapshot_manifest(), _cut_torn_line(), sha256_bytes(), utc_now_iso()

### Community 46 - "ndarray"
Cohesion: 0.28
Nodes (5): _as_rgb(), _Hdf5View, _rate(), _resized(), _uri()

### Community 47 - "shutil"
Cohesion: 0.29
Nodes (5): hdf5_two_good_one_broken(), lerobot_two_good_one_broken(), run_all(), test_c03(), src()

### Community 48 - "make_handler"
Cohesion: 0.27
Nodes (8): Fake, make_handler(), _body(), do_GET(), do_PUT(), _route(), _send(), server()

### Community 49 - "write_episode_video"
Cohesion: 0.36
Nodes (5): _cut(), _join(), need_av(), _open_out(), write_episode_video()

### Community 50 - "SchemaError"
Cohesion: 0.25
Nodes (3): adopt_schema(), SchemaError, test_differences_are_all_named()

### Community 52 - "cameras"
Cohesion: 0.32
Nodes (4): _write_tasks(), cameras(), index_stream(), _unfinished()

### Community 55 - "_RecordedView"
Cohesion: 0.33
Nodes (3): close(), _RecordedView, video_stream()

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 342 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **14 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `snapshots.py`, `RemoteDataset`, `cli/__init__.py`, `M2 acceptance tests (C05-C07, C10)`, `hdf5.py`, `robotdata_sdk/__init__.py`, `test_video.py`, `TrainingRun`, `lerobot.py`, `Layout`, `SourceSchema`, `Snapshot`, `build`, `Episode`, `Transient`, `quality.py`, `test_remote.py`, `train_remote.py`, `utc_now_iso`?**
  _High betweenness centrality (0.083) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `build()`) actually correct?**
  _`Dataset` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `snapshots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.0994535519125683 - nodes in this community are weakly interconnected._
- **Why does `Layout` connect `Layout` to `snapshots.py`, `RemoteDataset`, `Journal`, `Recorder`, `cli/__init__.py`, `Dataset`, `hdf5.py`, `_import_episode`, `import_rlds`, `CameraWriter`, `rlds.py`, `lerobot.py`, `import_lerobot`, `SourceSchema`, `common.py`, `Episode`?**
  _High betweenness centrality (0.057) - this node is a cross-community bridge._
- **Are the 20 inferred relationships involving `SourceSchema` (e.g. with `adopt_schema()` and `base_meta()`) actually correct?**
  _`SourceSchema` has 20 INFERRED edges - model-reasoned connections that need verification._
- **Should `Journal` be split into smaller, more focused modules?**
  _Cohesion score 0.1368421052631579 - nodes in this community are weakly interconnected._