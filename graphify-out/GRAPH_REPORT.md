# Graph Report - robotdata-sdk  (2026-12-23)

## Corpus Check
- 54 files · ~45,093 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 1070 nodes · 3209 edges · 42 communities (35 shown, 7 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 321 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `9e82e7d3`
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
- ExportError
- training.py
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
- lerobot.py
- Project root
- sys
- build
- EpochView
- publish
- test_auto.py
- test_agent_server.py
- snapshots.py
- Transient
- test_remote.py
- shutil
- .from_dict
- test_sync.py
- make_handler
- make_rlds_fixture.py

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 64 edges
2. `SourceSchema` - 46 edges
3. `Layout` - 41 edges
4. `import_lerobot()` - 39 edges
5. `record()` - 39 edges
6. `read_json()` - 38 edges
7. `RemoteDataset` - 37 edges
8. `export_lerobot()` - 37 edges
9. `import_rlds()` - 37 edges
10. `Snapshot` - 35 edges

## Surprising Connections (you probably didn't know these)
- `test_export_skips_excluded()` --calls--> `export_lerobot()`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/agent_server.py
- `test_core_never_opens_sockets()` --calls--> `main()`  [INFERRED]
  tests/test_c01.py → src/robotdata_sdk/cli/__init__.py
- `test_cli_review_publish_snapshots()` --calls--> `main()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/cli/__init__.py
- `test_cli_unimplemented_commands_say_so()` --calls--> `main()`  [EXTRACTED]
  tests/test_smoke.py → src/robotdata_sdk/cli/__init__.py
- `run_all()` --calls--> `import_hdf5()`  [INFERRED]
  tests/test_c03.py → src/robotdata_sdk/adapters/hdf5.py

## Import Cycles
- None detected.

## Communities (42 total, 7 thin omitted)

### Community 0 - "snapshots.py"
Cohesion: 0.12
Nodes (5): Issue, atomic_write_bytes(), fsync_dir(), sha256_bytes(), sha256_file()

### Community 1 - "RemoteDataset"
Cohesion: 0.13
Nodes (4): RemoteDataset, _retry(), ServerError, RunError

### Community 2 - "Episode"
Cohesion: 0.12
Nodes (3): Episode, EpisodeCheck, _order()

### Community 3 - "Recorder"
Cohesion: 0.07
Nodes (9): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, monotonic_ns() (+1 more)

### Community 4 - "Command line interface"
Cohesion: 0.13
Nodes (23): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_mcp() (+15 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.12
Nodes (34): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+26 more)

### Community 6 - "CI workflow"
Cohesion: 0.07
Nodes (42): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, os, python, jobs, c01-offline-wheel (+34 more)

### Community 7 - "hdf5.py"
Cohesion: 0.11
Nodes (22): default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, import_hdf5(), _natural_key(), _plain(), signature() (+14 more)

### Community 8 - "json"
Cohesion: 0.14
Nodes (19): export_lerobot(), import_lerobot(), _write_tasks(), rewrite_data(), test_changed_video_quarantines_episode(), test_defective_episodes_are_reported_and_good_ones_imported(), test_export_gym_recording_drops_only_final_observation(), test_export_refuses_existing_folder() (+11 more)

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.11
Nodes (19): main(), fake_arm_steps(), test_doctor_runs(), test_not_an_archive(), test_scan_and_verify(), test_verify_flags_tampering(), test_cli_scan_import_export(), record() (+11 more)

### Community 11 - "training.py"
Cohesion: 0.12
Nodes (11): mask_hash(), PublishError, _any_schema(), _build_index(), epoch_order(), _expand(), _Index, _numbers() (+3 more)

### Community 12 - "TrainingRun"
Cohesion: 0.09
Nodes (7): _ckpt(), _cut_torn_line(), _get(), parse_sample_id(), _ranges(), SampleReader, TrainingRun

### Community 13 - "sync.py"
Cohesion: 0.11
Nodes (8): cmd_sync(), show(), Http, _json(), SyncClient, SyncConflict, SyncReport, test_https_required_for_remote_hosts()

### Community 14 - "rlds.py"
Cohesion: 0.10
Nodes (20): default_field_map(), find_dataset_dir(), _flatten_features(), _flatten_values(), import_rlds(), is_rlds_dir(), RLDSFormatError, RLDSSource (+12 more)

### Community 15 - "quality.py"
Cohesion: 0.06
Nodes (27): Admission, admit(), _append(), decide(), _decisions_dir(), episode_facts(), EpisodeFacts, _evaluate_one() (+19 more)

### Community 16 - "SchemaError"
Cohesion: 0.12
Nodes (6): schema_from_lerobot(), _spec_for(), FieldSpec, infer_from_gym_spaces(), spec(), SchemaError

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.26
Nodes (7): greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails()

### Community 18 - "RemoteRun"
Cohesion: 0.12
Nodes (4): get(), RemoteRun, SnapshotUnavailable, Transient

### Community 19 - "_import_episode"
Cohesion: 0.12
Nodes (11): default_field_map(), _episode_end(), ExportReport, _find_stream(), _import_record(), _jsonable(), LeRobotFormatError, LeRobotSource (+3 more)

### Community 20 - "Layout"
Cohesion: 0.10
Nodes (8): _archive_bytes(), recover_incomplete(), _key(), _approx_row_bytes(), Layout, PartInfo, read_manifest(), write_manifest()

### Community 21 - "SourceSchema"
Cohesion: 0.23
Nodes (3): SourceSchema, PartWriter, save_schema()

### Community 22 - "Dataset"
Cohesion: 0.13
Nodes (11): Dataset, _choose_schema(), diff(), latest(), list_snapshots(), load(), require_available(), revert() (+3 more)

### Community 25 - "lerobot.py"
Cohesion: 0.10
Nodes (22): base_meta(), check_time(), coerce_or_issue(), content_hash(), episode_id_for(), features_hash(), ImportIssue, ImportReport (+14 more)

### Community 28 - "sys"
Cohesion: 0.08
Nodes (5): flat(), main(), RecorderStatus, test_core_never_opens_sockets(), test_cli_unimplemented_commands_say_so()

### Community 29 - "build"
Cohesion: 0.13
Nodes (27): build(), archives(), cli(), compare_versions(), copy_from_server(), decide_episode(), episode(), export_lerobot() (+19 more)

### Community 30 - "EpochView"
Cohesion: 0.18
Nodes (5): Batch, collate_numpy(), collate_torch(), EpochView, gen()

### Community 31 - "publish"
Cohesion: 0.09
Nodes (22): runs-on, steps, jobs, build, publish, name, on, release (+14 more)

### Community 32 - "test_auto.py"
Cohesion: 0.24
Nodes (9): fake_disk(), run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_reserved_space_is_not_counted_as_used(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two() (+1 more)

### Community 33 - "test_agent_server.py"
Cohesion: 0.21
Nodes (6): session(), main(), test_export_and_import_back(), test_review_and_publish(), job(), test_server_only_if_the_person_named_it()

### Community 34 - "snapshots.py"
Cohesion: 0.17
Nodes (13): evaluate(), group_splits(), local_author(), pin_splits(), pinned_splits(), revoke(), revoked_ids(), _set_latest() (+5 more)

### Community 36 - "test_remote.py"
Cohesion: 0.26
Nodes (8): connect(), _nothing(), test_key_is_required_and_https_outside(), test_known_revocation_holds_offline(), test_offline_start_uses_only_a_complete_copy(), test_refused_report_never_stops_training(), test_same_samples_and_order_as_a_local_run(), test_server_cannot_write_outside_the_cache()

### Community 37 - "shutil"
Cohesion: 0.26
Nodes (5): hdf5_two_good_one_broken(), lerobot_two_good_one_broken(), run_all(), test_c03(), src()

### Community 38 - ".from_dict"
Cohesion: 0.18
Nodes (10): arm_schema(), test_velocity_field_and_calibration(), test_older_schema_of_a_source_is_used_for_its_episodes(), rec(), test_bad_schema(), test_coerce_copies_input(), test_missing_action_stays_missing(), test_rejects_nan_and_wrong_shape() (+2 more)

### Community 39 - "test_sync.py"
Cohesion: 0.33
Nodes (9): client(), record(), test_cli_once(), test_conflict_stops_only_that_episode(), test_delivers_everything_once(), test_outage_backs_off_randomly_and_keeps_data(), test_restart_reconciles_with_server(), test_retry_after_is_honoured() (+1 more)

### Community 40 - "make_handler"
Cohesion: 0.27
Nodes (8): Fake, make_handler(), _body(), do_GET(), do_PUT(), _route(), _send(), server()

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 286 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `snapshots.py`, `RemoteDataset`, `Episode`, `snapshots.py`, `Command line interface`, `test_remote.py`, `M2 acceptance tests (C05-C07, C10)`, `hdf5.py`, `json`, `Transient`, `training.py`, `TrainingRun`, `quality.py`, `Layout`, `SourceSchema`, `lerobot.py`, `sys`, `build`?**
  _High betweenness centrality (0.092) - this node is a cross-community bridge._
- **Are the 28 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `SourceSchema`) actually correct?**
  _`Dataset` has 28 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `snapshots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11627906976744186 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `snapshots.py`, `RemoteDataset`, `.from_dict`, `Recorder acceptance tests (C01, C02, C08)`, `training.py`, `TrainingRun`, `sync.py`, `SchemaError`, `_import_episode`, `Layout`, `Dataset`, `lerobot.py`, `sys`?**
  _High betweenness centrality (0.084) - this node is a cross-community bridge._
- **Are the 15 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 15 INFERRED edges - model-reasoned connections that need verification._
- **Should `RemoteDataset` be split into smaller, more focused modules?**
  _Cohesion score 0.12773109243697478 - nodes in this community are weakly interconnected._