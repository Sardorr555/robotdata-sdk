# Graph Report - robotdata-sdk  (2026-12-26)

## Corpus Check
- 58 files · ~55,045 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 1251 nodes · 3838 edges · 52 communities (38 shown, 14 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 398 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `c5717197`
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
- _flatten_features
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
- build
- .episodes
- publish
- ExportError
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
- CameraView
- ndarray
- shutil
- write_episode_video
- cameras
- video.py
- Mp4Writer

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 70 edges
2. `SourceSchema` - 50 edges
3. `Layout` - 49 edges
4. `import_lerobot()` - 44 edges
5. `export_lerobot()` - 43 edges
6. `read_json()` - 41 edges
7. `record()` - 41 edges
8. `import_rlds()` - 39 edges
9. `import_hdf5()` - 38 edges
10. `Recorder` - 35 edges

## Surprising Connections (you probably didn't know these)
- `test_auto_boundaries_keep_the_frames_before_the_start()` --uses--> `MotionProfile`  [INFERRED]
  tests/test_video.py → src/robotdata_sdk/auto.py
- `test_one_video_per_attempt_for_a_player()` --calls--> `contact_sheet()`  [INFERRED]
  tests/test_video.py → src/robotdata_sdk/video.py
- `test_one_video_per_attempt_for_a_player()` --calls--> `write_episode_video()`  [INFERRED]
  tests/test_video.py → src/robotdata_sdk/video.py
- `test_attempts_in_one_foreign_file_do_not_mix()` --calls--> `_FileView`  [INFERRED]
  tests/test_video.py → src/robotdata_sdk/video.py
- `test_attempts_in_one_foreign_file_do_not_mix()` --calls--> `write_episode_video()`  [INFERRED]
  tests/test_video.py → src/robotdata_sdk/video.py

## Import Cycles
- None detected.

## Communities (52 total, 14 thin omitted)

### Community 0 - "snapshots.py"
Cohesion: 0.10
Nodes (12): _archive_bytes(), read_manifest(), _json(), _cut_torn_line(), epoch_order(), atomic_write_bytes(), atomic_write_json(), canonical_json() (+4 more)

### Community 2 - "Journal"
Cohesion: 0.23
Nodes (4): write_imported_episode(), _approx_row_bytes(), Journal, PartWriter

### Community 3 - "Recorder"
Cohesion: 0.05
Nodes (20): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, monotonic_ns() (+12 more)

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
Cohesion: 0.16
Nodes (14): check_time(), default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, _import_file(), import_hdf5(), _natural_key() (+6 more)

### Community 8 - "_import_episode"
Cohesion: 0.15
Nodes (6): _import_episode(), LeRobotFormatError, LeRobotSource, _table_arrays(), _verify_export(), test_fixture_shape_matches_c03_requirements()

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.18
Nodes (9): fake_arm_steps(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts(), test_rollout_requires_policy(), test_schema_file_persisted(), test_try_log_latency_p99() (+1 more)

### Community 10 - "robotdata_sdk/__init__.py"
Cohesion: 0.13
Nodes (4): RecorderStatus, get(), PublishError, SnapshotUnavailable

### Community 11 - "test_video.py"
Cohesion: 0.16
Nodes (21): image(), number(), record(), step(), test_attempts_in_one_foreign_file_do_not_mix(), test_auto_boundaries_keep_the_frames_before_the_start(), test_bad_frames_are_refused(), test_c04_nothing_is_hidden_in_a_recording_with_faults() (+13 more)

### Community 12 - "TrainingRun"
Cohesion: 0.05
Nodes (15): Batch, _ckpt(), collate_numpy(), collate_torch(), EpochView, gen(), _get(), _Index (+7 more)

### Community 13 - "SyncClient"
Cohesion: 0.07
Nodes (11): cmd_sync(), Http, SyncClient, SyncConflict, SyncReport, Transient, FakeTeam, patch() (+3 more)

### Community 14 - "_flatten_features"
Cohesion: 0.25
Nodes (5): find_dataset_dir(), _flatten_features(), is_rlds_dir(), RLDSFormatError, _tfds()

### Community 15 - "lerobot.py"
Cohesion: 0.18
Nodes (13): _camera_key(), default_field_map(), _encode_cameras(), _episode_end(), export_lerobot(), ExportReport, _find_stream(), _import_record() (+5 more)

### Community 16 - "FieldSpec"
Cohesion: 0.13
Nodes (4): FieldSpec, infer_from_gym_spaces(), spec(), arm_schema()

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.23
Nodes (7): greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails()

### Community 19 - "import_lerobot"
Cohesion: 0.12
Nodes (18): import_lerobot(), _write_tasks(), rewrite_data(), test_changed_video_quarantines_episode(), test_defective_episodes_are_reported_and_good_ones_imported(), test_export_gym_recording_drops_only_final_observation(), test_export_refuses_existing_folder(), test_export_round_trip_equals_source() (+10 more)

### Community 20 - "Layout"
Cohesion: 0.10
Nodes (8): EpisodeCheck, finish(), recover_incomplete(), _key(), Layout, write_manifest(), _archive_files(), files_to_send()

### Community 21 - "SourceSchema"
Cohesion: 0.23
Nodes (4): base_meta(), SourceSchema, save_schema(), test_import_joins_a_dataset_with_the_same_signals()

### Community 22 - "Snapshot"
Cohesion: 0.14
Nodes (11): mask_hash(), target_mask(), diff(), make_row(), require_available(), Snapshot, verify(), _any_schema() (+3 more)

### Community 25 - "common.py"
Cohesion: 0.11
Nodes (17): adopt_schema(), coerce_or_issue(), content_hash(), episode_id_for(), features_hash(), ImportIssue, ImportReport, remember_field_map() (+9 more)

### Community 29 - "build"
Cohesion: 0.14
Nodes (28): build(), archives(), cli(), compare_versions(), copy_from_server(), decide_episode(), episode(), export_lerobot() (+20 more)

### Community 30 - ".episodes"
Cohesion: 0.13
Nodes (3): Issue, _order(), test_c01_offline_record_and_move_archive()

### Community 31 - "publish"
Cohesion: 0.09
Nodes (22): runs-on, steps, jobs, build, publish, name, on, release (+14 more)

### Community 33 - "test_agent_server.py"
Cohesion: 0.18
Nodes (8): session(), main(), test_an_ai_sees_the_cameras(), test_export_and_import_back(), test_review_and_publish(), job(), test_server_only_if_the_person_named_it(), test_cli_says_what_to_do()

### Community 34 - "quality.py"
Cohesion: 0.09
Nodes (21): admit(), _append(), camera_facts(), decide(), _decisions_dir(), episode_facts(), EpisodeFacts, _evaluate_one() (+13 more)

### Community 36 - "test_remote.py"
Cohesion: 0.19
Nodes (13): connect(), _nothing(), team(), test_crash_before_the_first_checkpoint_starts_over(), test_known_revocation_holds_offline(), test_offline_start_uses_only_a_complete_copy(), test_older_schema_of_a_source_is_used_for_its_episodes(), rec() (+5 more)

### Community 37 - "Dataset"
Cohesion: 0.10
Nodes (24): Dataset, Admission, evaluate(), group_splits(), pin_splits(), pinned_splits(), revoked_ids(), build_rows() (+16 more)

### Community 38 - "numpy"
Cohesion: 0.18
Nodes (17): make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order(), test_reimport_is_idempotent() (+9 more)

### Community 39 - "test_sync.py"
Cohesion: 0.16
Nodes (17): client(), Fake, make_handler(), _body(), do_GET(), do_PUT(), _route(), _send() (+9 more)

### Community 40 - "import_rlds"
Cohesion: 0.15
Nodes (16): default_field_map(), _flatten_values(), import_rlds(), RLDSSource, _spec(), _scan_other_formats(), by_file(), test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes() (+8 more)

### Community 42 - "train_remote.py"
Cohesion: 0.31
Nodes (3): flat(), main(), test_key_is_required_and_https_outside()

### Community 43 - "CameraWriter"
Cohesion: 0.12
Nodes (3): PartInfo, Camera, CameraWriter

### Community 46 - "ndarray"
Cohesion: 0.27
Nodes (5): Episode, _as_rgb(), _Hdf5View, _resized(), _uri()

### Community 47 - "shutil"
Cohesion: 0.23
Nodes (5): hdf5_two_good_one_broken(), lerobot_two_good_one_broken(), run_all(), test_c03(), src()

### Community 49 - "write_episode_video"
Cohesion: 0.16
Nodes (7): _cut(), _Decoder, _FileView, _join(), need_av(), _open_out(), write_episode_video()

### Community 55 - "video.py"
Cohesion: 0.16
Nodes (7): is_video_stream(), close(), index_stream(), _OpenPart, _rate(), _unfinished(), video_stream()

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 343 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **14 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `snapshots.py`, `RemoteDataset`, `quality.py`, `cli/__init__.py`, `M2 acceptance tests (C05-C07, C10)`, `test_remote.py`, `hdf5.py`, `robotdata_sdk/__init__.py`, `train_remote.py`, `TrainingRun`, `SyncClient`, `lerobot.py`, `Layout`, `SourceSchema`, `Snapshot`, `build`, `.episodes`?**
  _High betweenness centrality (0.097) - this node is a cross-community bridge._
- **Are the 32 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `build()`) actually correct?**
  _`Dataset` has 32 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `snapshots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10225988700564972 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `snapshots.py`, `RemoteDataset`, `Journal`, `Dataset`, `hdf5.py`, `_import_episode`, `import_rlds`, `robotdata_sdk/__init__.py`, `Recorder acceptance tests (C01, C02, C08)`, `TrainingRun`, `SyncClient`, `lerobot.py`, `FieldSpec`, `import_lerobot`, `Layout`, `Snapshot`, `common.py`?**
  _High betweenness centrality (0.055) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `SourceSchema` (e.g. with `adopt_schema()` and `base_meta()`) actually correct?**
  _`SourceSchema` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Should `Recorder` be split into smaller, more focused modules?**
  _Cohesion score 0.05258033106134372 - nodes in this community are weakly interconnected._