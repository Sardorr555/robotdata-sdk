# Graph Report - robotdata-sdk  (2026-12-23)

## Corpus Check
- 56 files · ~47,466 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 1107 nodes · 3390 edges · 45 communities (35 shown, 10 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 346 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `0e34a198`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- snapshots.py
- RemoteDataset
- common.py
- Recorder
- cli/__init__.py
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- hdf5.py
- json
- Recorder acceptance tests (C01, C02, C08)
- snapshots.py
- .usage
- TrainingRun
- sync.py
- rlds.py
- interventions
- SchemaError
- Gymnasium wrapper tests
- RunError
- Any
- Layout
- SourceSchema
- Dataset
- Reporter
- ImportReport
- Project root
- sys
- build
- EpochView
- publish
- test_auto.py
- test_agent_server.py
- Dataset
- SnapshotUnavailable
- test_remote.py
- Any
- numpy
- test_sync.py
- import_rlds
- make_rlds_fixture.py
- train_remote.py
- RLDSFormatError
- auto.py

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 66 edges
2. `SourceSchema` - 50 edges
3. `Layout` - 44 edges
4. `import_lerobot()` - 43 edges
5. `read_json()` - 41 edges
6. `record()` - 41 edges
7. `import_rlds()` - 39 edges
8. `import_hdf5()` - 37 edges
9. `export_lerobot()` - 37 edges
10. `build()` - 33 edges

## Surprising Connections (you probably didn't know these)
- `test_time_is_never_guessed()` --uses--> `HDF5FormatError`  [INFERRED]
  tests/test_hdf5.py → src/robotdata_sdk/adapters/hdf5.py
- `test_c10_microbatches_cancel_mask_export()` --calls--> `export_lerobot()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/adapters/lerobot.py
- `test_needs_fps_and_image_decision()` --uses--> `RLDSFormatError`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_not_rlds()` --uses--> `RLDSFormatError`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_not_rlds()` --uses--> `RLDSSource`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py

## Import Cycles
- None detected.

## Communities (45 total, 10 thin omitted)

### Community 0 - "snapshots.py"
Cohesion: 0.11
Nodes (7): _import_record(), epoch_order(), atomic_write_bytes(), fsync_dir(), new_id(), read_json(), sha256_file()

### Community 2 - "common.py"
Cohesion: 0.11
Nodes (12): features_hash(), remember_field_map(), write_imported_episode(), _approx_row_bytes(), Journal, PartInfo, PartWriter, write_manifest() (+4 more)

### Community 3 - "Recorder"
Cohesion: 0.07
Nodes (11): AutoRecorder, SegmentProfile, RecordingWrapper, wrap(), _archive_bytes(), _OpenEpisode, Recorder, infer_from_gym_spaces() (+3 more)

### Community 4 - "cli/__init__.py"
Cohesion: 0.06
Nodes (38): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_mcp() (+30 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.11
Nodes (36): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+28 more)

### Community 6 - "CI workflow"
Cohesion: 0.07
Nodes (42): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, os, python, jobs, c01-offline-wheel (+34 more)

### Community 7 - "hdf5.py"
Cohesion: 0.15
Nodes (14): check_time(), schema_from_map(), default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, _import_file(), import_hdf5() (+6 more)

### Community 8 - "json"
Cohesion: 0.05
Nodes (41): default_field_map(), _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream(), _hf_type(), _import_episode() (+33 more)

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.13
Nodes (14): arm_schema(), fake_arm_steps(), test_velocity_field_and_calibration(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts(), test_rollout_requires_policy() (+6 more)

### Community 10 - "snapshots.py"
Cohesion: 0.13
Nodes (13): mask_hash(), Rule, save_rule(), RecorderStatus, _choose_schema(), composition_hash(), publish(), PublishError (+5 more)

### Community 11 - ".usage"
Cohesion: 0.29
Nodes (4): _expand(), _rollback_cuts(), _rolled_back(), sample_id()

### Community 12 - "TrainingRun"
Cohesion: 0.16
Nodes (3): parse_sample_id(), _ranges(), TrainingRun

### Community 13 - "sync.py"
Cohesion: 0.07
Nodes (11): cmd_sync(), Http, _json(), SyncClient, SyncConflict, SyncReport, Transient, FakeTeam (+3 more)

### Community 14 - "rlds.py"
Cohesion: 0.18
Nodes (12): content_hash(), episode_id_for(), default_field_map(), _flatten_features(), _flatten_values(), _import_episode(), _plain(), RLDSSource (+4 more)

### Community 15 - "interventions"
Cohesion: 0.18
Nodes (6): episode_facts(), EpisodeFacts, Interval, intervention_rows(), interventions(), target_mask()

### Community 16 - "SchemaError"
Cohesion: 0.11
Nodes (6): adopt_schema(), coerce_or_issue(), resolve_field_map(), FieldSpec, SchemaError, test_differences_are_all_named()

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.19
Nodes (7): greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails()

### Community 19 - "Any"
Cohesion: 0.15
Nodes (4): _ckpt(), _get(), _numbers(), SampleReader

### Community 20 - "Layout"
Cohesion: 0.10
Nodes (8): EpisodeCheck, Issue, recover_incomplete(), _key(), Layout, read_manifest(), _archive_files(), files_to_send()

### Community 22 - "Dataset"
Cohesion: 0.11
Nodes (11): diff(), latest(), load(), require_available(), revert(), Snapshot, verify(), _any_schema() (+3 more)

### Community 25 - "ImportReport"
Cohesion: 0.24
Nodes (5): base_meta(), ImportIssue, ImportReport, revision_hash(), save_import_record()

### Community 29 - "build"
Cohesion: 0.13
Nodes (28): build(), archives(), cli(), compare_versions(), copy_from_server(), decide_episode(), episode(), export_lerobot() (+20 more)

### Community 30 - "EpochView"
Cohesion: 0.13
Nodes (6): Batch, collate_numpy(), collate_torch(), EpochView, gen(), _Index

### Community 31 - "publish"
Cohesion: 0.09
Nodes (22): runs-on, steps, jobs, build, publish, name, on, release (+14 more)

### Community 32 - "test_auto.py"
Cohesion: 0.24
Nodes (9): fake_disk(), run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_reserved_space_is_not_counted_as_used(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two() (+1 more)

### Community 33 - "test_agent_server.py"
Cohesion: 0.19
Nodes (7): session(), main(), test_export_and_import_back(), test_review_and_publish(), job(), test_server_only_if_the_person_named_it(), test_cli_says_what_to_do()

### Community 34 - "Dataset"
Cohesion: 0.09
Nodes (20): Dataset, Episode, _order(), Admission, admit(), _append(), decide(), _decisions_dir() (+12 more)

### Community 35 - "SnapshotUnavailable"
Cohesion: 0.18
Nodes (4): get(), _retry(), ServerError, SnapshotUnavailable

### Community 36 - "test_remote.py"
Cohesion: 0.36
Nodes (7): connect(), _nothing(), test_known_revocation_holds_offline(), test_offline_start_uses_only_a_complete_copy(), test_refused_report_never_stops_training(), test_same_samples_and_order_as_a_local_run(), test_server_cannot_write_outside_the_cache()

### Community 37 - "Any"
Cohesion: 0.19
Nodes (6): build_rows(), _Lock, make_row(), _row_for(), _sort_key(), sort_rows()

### Community 38 - "numpy"
Cohesion: 0.21
Nodes (15): make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order(), test_reimport_is_idempotent() (+7 more)

### Community 39 - "test_sync.py"
Cohesion: 0.16
Nodes (17): client(), Fake, make_handler(), _body(), do_GET(), do_PUT(), _route(), _send() (+9 more)

### Community 40 - "import_rlds"
Cohesion: 0.29
Nodes (9): import_rlds(), by_file(), test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes(), test_export_skips_excluded(), test_import_semantics(), test_keep_last_action_is_a_new_revision(), test_needs_fps_and_image_decision(), test_reimport_no_duplicates() (+1 more)

### Community 42 - "train_remote.py"
Cohesion: 0.31
Nodes (3): flat(), main(), test_key_is_required_and_https_outside()

### Community 43 - "RLDSFormatError"
Cohesion: 0.36
Nodes (3): find_dataset_dir(), is_rlds_dir(), RLDSFormatError

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 299 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **10 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `snapshots.py`, `RemoteDataset`, `common.py`, `cli/__init__.py`, `M2 acceptance tests (C05-C07, C10)`, `Any`, `hdf5.py`, `json`, `snapshots.py`, `train_remote.py`, `sync.py`, `Layout`, `SourceSchema`, `Dataset`, `build`?**
  _High betweenness centrality (0.085) - this node is a cross-community bridge._
- **Are the 29 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `build()`) actually correct?**
  _`Dataset` has 29 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `snapshots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.11465892597968069 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `snapshots.py`, `RemoteDataset`, `common.py`, `Dataset`, `Recorder`, `hdf5.py`, `json`, `import_rlds`, `snapshots.py`, `Recorder acceptance tests (C01, C02, C08)`, `sync.py`, `rlds.py`, `SchemaError`, `Any`, `Dataset`, `ImportReport`, `EpochView`?**
  _High betweenness centrality (0.067) - this node is a cross-community bridge._
- **Are the 19 inferred relationships involving `SourceSchema` (e.g. with `adopt_schema()` and `base_meta()`) actually correct?**
  _`SourceSchema` has 19 INFERRED edges - model-reasoned connections that need verification._
- **Should `common.py` be split into smaller, more focused modules?**
  _Cohesion score 0.10795454545454546 - nodes in this community are weakly interconnected._