# Graph Report - robotdata-sdk  (2026-12-15)

## Corpus Check
- cluster-only mode — file stats not available

## Summary
- 714 nodes · 2335 edges · 28 communities (21 shown, 7 thin omitted)
- Extraction: 87% EXTRACTED · 13% INFERRED · 0% AMBIGUOUS · INFERRED: 302 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `3c6644f9`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- Dataset API, admission rules and decisions
- Shared import machinery (field maps, ids, reports)
- Local storage: layout, parts, manifests
- Recorder and Gymnasium wrapper
- Command line interface
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- LeRobot v3 export
- LeRobot v3 reader
- Recorder acceptance tests (C01, C02, C08)
- LeRobot import/export tests
- Snapshot verification and diff
- Training runs and journal
- HDF5 importer tests
- Batches and epoch views
- Publishing and epoch order
- Sample index and reader
- Gymnasium wrapper tests
- C03 acceptance test
- Interventions and target masks
- Journal accounting and rollback
- Manual decision tests
- RLDS fixture generator
- Project root

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 61 edges
2. `SourceSchema` - 42 edges
3. `Layout` - 39 edges
4. `import_lerobot()` - 39 edges
5. `export_lerobot()` - 38 edges
6. `import_rlds()` - 37 edges
7. `import_hdf5()` - 35 edges
8. `TrainingRun` - 29 edges
9. `_import_episode()` - 29 edges
10. `Recorder` - 28 edges

## Surprising Connections (you probably didn't know these)
- `test_time_is_never_guessed()` --uses--> `HDF5FormatError`  [INFERRED]
  tests/test_hdf5.py → src/robotdata_sdk/adapters/hdf5.py
- `test_not_rlds()` --uses--> `RLDSFormatError`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_not_rlds()` --uses--> `RLDSSource`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_export_gym_recording_drops_only_final_observation()` --uses--> `ExportError`  [INFERRED]
  tests/test_lerobot.py → src/robotdata_sdk/adapters/lerobot.py
- `test_export_refuses_existing_folder()` --uses--> `ExportError`  [INFERRED]
  tests/test_lerobot.py → src/robotdata_sdk/adapters/lerobot.py

## Import Cycles
- None detected.

## Communities (28 total, 7 thin omitted)

### Community 0 - "Dataset API, admission rules and decisions"
Cohesion: 0.05
Nodes (47): features_hash(), remember_field_map(), Dataset, Episode, EpisodeCheck, _order(), Admission, _append() (+39 more)

### Community 1 - "Shared import machinery (field maps, ids, reports)"
Cohesion: 0.05
Nodes (48): base_meta(), check_time(), coerce_or_issue(), content_hash(), episode_id_for(), ImportIssue, ImportReport, resolve_field_map() (+40 more)

### Community 2 - "Local storage: layout, parts, manifests"
Cohesion: 0.07
Nodes (10): Issue, recover_incomplete(), SourceSchema, _approx_row_bytes(), Layout, PartInfo, PartWriter, read_manifest() (+2 more)

### Community 3 - "Recorder and Gymnasium wrapper"
Cohesion: 0.06
Nodes (11): RecordingWrapper, wrap(), _OpenEpisode, Recorder, infer_from_gym_spaces(), spec(), SchemaError, arm_schema() (+3 more)

### Community 4 - "Command line interface"
Cohesion: 0.12
Nodes (27): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_publish() (+19 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.19
Nodes (23): corrupt(), record(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version(), test_c10_microbatches_cancel_mask_export() (+15 more)

### Community 6 - "CI workflow"
Cohesion: 0.09
Nodes (29): HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, jobs, lerobot-reference, oldest-deps, rlds-and-c03, test, runs-on (+21 more)

### Community 7 - "LeRobot v3 export"
Cohesion: 0.14
Nodes (14): default_field_map(), _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream(), _hf_type(), _import_record() (+6 more)

### Community 8 - "LeRobot v3 reader"
Cohesion: 0.15
Nodes (7): _import_episode(), LeRobotFormatError, LeRobotSource, _stats(), _table_arrays(), test_fixture_shape_matches_c03_requirements(), test_rejects_old_versions()

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.14
Nodes (14): fake_arm_steps(), greedy(), test_c02_twenty_attempts(), record(), test_c01_offline_record_and_move_archive(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts() (+6 more)

### Community 10 - "LeRobot import/export tests"
Cohesion: 0.15
Nodes (16): import_lerobot(), rewrite_data(), test_changed_video_quarantines_episode(), test_defective_episodes_are_reported_and_good_ones_imported(), test_export_gym_recording_drops_only_final_observation(), test_export_refuses_existing_folder(), test_export_round_trip_equals_source(), test_import_values_match_source() (+8 more)

### Community 11 - "Snapshot verification and diff"
Cohesion: 0.16
Nodes (8): diff(), require_available(), Snapshot, SnapshotUnavailable, verify(), _any_schema(), _build_index(), sample_id()

### Community 13 - "HDF5 importer tests"
Cohesion: 0.22
Nodes (14): make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order(), test_reimport_is_idempotent() (+6 more)

### Community 14 - "Batches and epoch views"
Cohesion: 0.18
Nodes (5): Batch, collate_numpy(), collate_torch(), EpochView, gen()

### Community 15 - "Publishing and epoch order"
Cohesion: 0.18
Nodes (4): PublishError, _ckpt(), epoch_order(), sha256_file()

### Community 16 - "Sample index and reader"
Cohesion: 0.15
Nodes (4): _Index, parse_sample_id(), _ranges(), SampleReader

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.26
Nodes (5): ReachEnv, test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails()

### Community 18 - "C03 acceptance test"
Cohesion: 0.26
Nodes (6): hdf5_two_good_one_broken(), lerobot_two_good_one_broken(), run_all(), test_c03(), src(), test_not_rlds()

### Community 19 - "Interventions and target masks"
Cohesion: 0.25
Nodes (5): Interval, intervention_rows(), interventions(), target_mask(), test_interventions_and_target_mask()

### Community 20 - "Journal accounting and rollback"
Cohesion: 0.24
Nodes (4): _expand(), _get(), _rollback_cuts(), _rolled_back()

### Community 21 - "Manual decision tests"
Cohesion: 0.29
Nodes (3): record_without_end(), test_incomplete_cannot_be_approved(), test_manual_decisions_are_separate_and_limited()

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 181 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **7 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset API, admission rules and decisions` to `Shared import machinery (field maps, ids, reports)`, `Local storage: layout, parts, manifests`, `Command line interface`, `M2 acceptance tests (C05-C07, C10)`, `LeRobot v3 export`, `Recorder acceptance tests (C01, C02, C08)`, `Snapshot verification and diff`, `Training runs and journal`, `Publishing and epoch order`, `Manual decision tests`?**
  _High betweenness centrality (0.107) - this node is a cross-community bridge._
- **Are the 30 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `_open()`) actually correct?**
  _`Dataset` has 30 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `Dataset API, admission rules and decisions` be split into smaller, more focused modules?**
  _Cohesion score 0.05442278860569715 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `Local storage: layout, parts, manifests` to `Dataset API, admission rules and decisions`, `Shared import machinery (field maps, ids, reports)`, `Recorder and Gymnasium wrapper`, `LeRobot v3 export`, `LeRobot v3 reader`, `Recorder acceptance tests (C01, C02, C08)`, `Snapshot verification and diff`, `Publishing and epoch order`, `Sample index and reader`?**
  _High betweenness centrality (0.078) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `Shared import machinery (field maps, ids, reports)` be split into smaller, more focused modules?**
  _Cohesion score 0.05352968676951847 - nodes in this community are weakly interconnected._