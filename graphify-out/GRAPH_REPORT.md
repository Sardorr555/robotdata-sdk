# Graph Report - robotdata-sdk  (2026-12-22)

## Corpus Check
- 49 files · ~41,999 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 984 nodes · 3079 edges · 41 communities (32 shown, 9 thin omitted)
- Extraction: 89% EXTRACTED · 11% INFERRED · 0% AMBIGUOUS · INFERRED: 344 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `4d427efd`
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
- import_lerobot
- Recorder acceptance tests (C01, C02, C08)
- Dataset
- Snapshot verification and diff
- TrainingRun
- sync.py
- rlds.py
- Any
- lerobot.py
- Gymnasium wrapper tests
- RemoteRun
- evaluate
- Layout
- SourceSchema
- quality.py
- Reporter
- rlds.py
- Project root
- sys
- test_hdf5.py
- write_imported_episode
- main
- test_auto.py
- test_rlds.py
- Any
- Transient
- test_remote.py
- make_rlds_fixture.py
- ServerError
- pinned_splits

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 64 edges
2. `SourceSchema` - 46 edges
3. `Layout` - 41 edges
4. `import_lerobot()` - 39 edges
5. `RemoteDataset` - 38 edges
6. `export_lerobot()` - 38 edges
7. `read_json()` - 38 edges
8. `import_rlds()` - 37 edges
9. `Snapshot` - 35 edges
10. `import_hdf5()` - 35 edges

## Surprising Connections (you probably didn't know these)
- `test_finds_dataset_and_structure()` --calls--> `RLDSSource`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes()` --calls--> `import_rlds()`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_core_never_opens_sockets()` --calls--> `main()`  [INFERRED]
  tests/test_c01.py → src/robotdata_sdk/cli/__init__.py
- `connect()` --uses--> `RemoteDataset`  [INFERRED]
  tests/test_remote.py → src/robotdata_sdk/remote.py
- `test_diff_and_revert()` --calls--> `history()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/snapshots.py

## Import Cycles
- None detected.

## Communities (41 total, 9 thin omitted)

### Community 0 - "snapshots.py"
Cohesion: 0.06
Nodes (32): _archive_bytes(), _key(), get(), composition_hash(), latest(), list_snapshots(), load(), _Lock (+24 more)

### Community 1 - "RemoteDataset"
Cohesion: 0.21
Nodes (3): RemoteDataset, _retry(), RunError

### Community 2 - "Episode"
Cohesion: 0.17
Nodes (3): Episode, Issue, _order()

### Community 3 - "Recorder"
Cohesion: 0.06
Nodes (11): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, RecorderStatus (+3 more)

### Community 4 - "Command line interface"
Cohesion: 0.13
Nodes (26): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_publish() (+18 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.13
Nodes (33): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+25 more)

### Community 6 - "CI workflow"
Cohesion: 0.08
Nodes (33): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, jobs, c01-offline-wheel, lerobot-reference, oldest-deps (+25 more)

### Community 7 - "hdf5.py"
Cohesion: 0.16
Nodes (14): check_time(), default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, _import_file(), import_hdf5(), _natural_key() (+6 more)

### Community 8 - "import_lerobot"
Cohesion: 0.05
Nodes (37): default_field_map(), _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream(), _hf_type(), import_lerobot() (+29 more)

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.12
Nodes (16): arm_schema(), fake_arm_steps(), test_velocity_field_and_calibration(), test_clock_running_backwards_is_excluded(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts() (+8 more)

### Community 10 - "Dataset"
Cohesion: 0.22
Nodes (7): Dataset, EpisodeCheck, _choose_schema(), _any_schema(), _build_index(), test_c02_twenty_attempts(), test_c01_offline_record_and_move_archive()

### Community 12 - "TrainingRun"
Cohesion: 0.05
Nodes (15): Batch, _ckpt(), collate_numpy(), collate_torch(), EpochView, gen(), _get(), _Index (+7 more)

### Community 13 - "sync.py"
Cohesion: 0.07
Nodes (22): Http, _json(), SyncClient, SyncReport, client(), Fake, make_handler(), _body() (+14 more)

### Community 14 - "rlds.py"
Cohesion: 0.13
Nodes (14): content_hash(), episode_id_for(), default_field_map(), find_dataset_dir(), _flatten_features(), _flatten_values(), _import_episode(), is_rlds_dir() (+6 more)

### Community 15 - "Any"
Cohesion: 0.20
Nodes (6): episode_facts(), EpisodeFacts, Interval, intervention_rows(), interventions(), target_mask()

### Community 16 - "lerobot.py"
Cohesion: 0.13
Nodes (5): _import_episode(), schema_from_lerobot(), _spec_for(), _table_arrays(), FieldSpec

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.17
Nodes (9): greedy(), ReachEnv, test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails(), test_coerce_copies_input(), test_missing_action_stays_missing() (+1 more)

### Community 19 - "evaluate"
Cohesion: 0.17
Nodes (7): Admission, admit(), evaluate(), _evaluate_one(), load_rule(), Rule, save_rule()

### Community 20 - "Layout"
Cohesion: 0.17
Nodes (3): recover_incomplete(), Layout, write_manifest()

### Community 21 - "SourceSchema"
Cohesion: 0.38
Nodes (3): base_meta(), SourceSchema, save_schema()

### Community 22 - "quality.py"
Cohesion: 0.23
Nodes (6): _append(), decide(), _decisions_dir(), last_decision(), local_author(), revoke()

### Community 25 - "rlds.py"
Cohesion: 0.13
Nodes (11): coerce_or_issue(), features_hash(), ImportIssue, ImportReport, remember_field_map(), resolve_field_map(), revision_hash(), save_import_record() (+3 more)

### Community 28 - "sys"
Cohesion: 0.10
Nodes (3): flat(), main(), test_core_never_opens_sockets()

### Community 29 - "test_hdf5.py"
Cohesion: 0.29
Nodes (11): make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order(), test_reimport_is_idempotent() (+3 more)

### Community 30 - "write_imported_episode"
Cohesion: 0.18
Nodes (5): write_imported_episode(), _approx_row_bytes(), Journal, PartInfo, PartWriter

### Community 31 - "main"
Cohesion: 0.20
Nodes (11): main(), test_doctor_runs(), test_not_an_archive(), test_scan_and_verify(), test_verify_flags_tampering(), test_cli_scan_import_export(), test_cli_review_publish_snapshots(), record() (+3 more)

### Community 32 - "test_auto.py"
Cohesion: 0.24
Nodes (9): fake_disk(), run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_reserved_space_is_not_counted_as_used(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two() (+1 more)

### Community 33 - "test_rlds.py"
Cohesion: 0.18
Nodes (10): by_file(), test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes(), test_export_skips_excluded(), test_finds_dataset_and_structure(), test_import_semantics(), test_keep_last_action_is_a_new_revision(), test_needs_fps_and_image_decision(), test_not_rlds() (+2 more)

### Community 34 - "Any"
Cohesion: 0.21
Nodes (8): mask_hash(), revoked_ids(), build_rows(), make_row(), _row_for(), _sort_key(), sort_rows(), verify()

### Community 35 - "Transient"
Cohesion: 0.24
Nodes (3): Transient, FakeTeam, patch()

### Community 36 - "test_remote.py"
Cohesion: 0.33
Nodes (7): connect(), _nothing(), test_known_revocation_holds_offline(), test_offline_start_uses_only_a_complete_copy(), test_refused_report_never_stops_training(), test_same_samples_and_order_as_a_local_run(), test_server_cannot_write_outside_the_cache()

### Community 40 - "pinned_splits"
Cohesion: 0.33
Nodes (4): group_splits(), pin_splits(), pinned_splits(), split_conflicts()

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 258 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **9 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `snapshots.py`, `RemoteDataset`, `Episode`, `Command line interface`, `M2 acceptance tests (C05-C07, C10)`, `hdf5.py`, `import_lerobot`, `Snapshot verification and diff`, `TrainingRun`, `lerobot.py`, `Gymnasium wrapper tests`, `evaluate`, `Layout`, `SourceSchema`, `quality.py`, `Any`, `Transient`, `.open_cache`, `ServerError`, `pinned_splits`?**
  _High betweenness centrality (0.087) - this node is a cross-community bridge._
- **Are the 29 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `_open()`) actually correct?**
  _`Dataset` has 29 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `snapshots.py` be split into smaller, more focused modules?**
  _Cohesion score 0.06315789473684211 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `snapshots.py`, `RemoteDataset`, `Recorder`, `hdf5.py`, `import_lerobot`, `Recorder acceptance tests (C01, C02, C08)`, `Dataset`, `TrainingRun`, `sync.py`, `rlds.py`, `lerobot.py`, `Gymnasium wrapper tests`, `Layout`, `rlds.py`, `write_imported_episode`?**
  _High betweenness centrality (0.074) - this node is a cross-community bridge._
- **Are the 15 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 15 INFERRED edges - model-reasoned connections that need verification._
- **Should `Recorder` be split into smaller, more focused modules?**
  _Cohesion score 0.05839727195225917 - nodes in this community are weakly interconnected._