# Graph Report - robotdata-sdk  (2026-12-15)

## Corpus Check
- 44 files · ~32,702 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 771 nodes · 2481 edges · 28 communities (24 shown, 4 thin omitted)
- Extraction: 87% EXTRACTED · 13% INFERRED · 0% AMBIGUOUS · INFERRED: 333 edges (avg confidence: 0.88)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `8838af13`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- training.py
- hdf5.py
- SourceSchema
- Recorder
- Command line interface
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- lerobot.py
- import_lerobot
- Recorder acceptance tests (C01, C02, C08)
- Dataset
- Snapshot verification and diff
- TrainingRun
- HDF5 importer tests
- .check_episode
- robotdata_sdk/__init__.py
- numpy
- Gymnasium wrapper tests
- pytest
- quality.py
- Layout
- main
- c01_offline.py
- _Lock
- import_rlds
- Project root

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 59 edges
2. `SourceSchema` - 42 edges
3. `import_lerobot()` - 39 edges
4. `export_lerobot()` - 38 edges
5. `Layout` - 37 edges
6. `import_rlds()` - 37 edges
7. `import_hdf5()` - 35 edges
8. `Recorder` - 34 edges
9. `_import_episode()` - 29 edges
10. `record()` - 29 edges

## Surprising Connections (you probably didn't know these)
- `test_finds_dataset_and_structure()` --calls--> `RLDSSource`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes()` --calls--> `import_rlds()`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_c10_microbatches_cancel_mask_export()` --uses--> `ExportError`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/adapters/lerobot.py
- `test_c10_microbatches_cancel_mask_export()` --calls--> `export_lerobot()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/adapters/lerobot.py
- `test_export_skips_excluded()` --calls--> `export_lerobot()`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/lerobot.py

## Import Cycles
- None detected.

## Communities (28 total, 4 thin omitted)

### Community 0 - "training.py"
Cohesion: 0.08
Nodes (18): _archive_bytes(), composition_hash(), _approx_row_bytes(), PartInfo, read_manifest(), write_manifest(), epoch_order(), _expand() (+10 more)

### Community 1 - "hdf5.py"
Cohesion: 0.15
Nodes (14): check_time(), default_field_map(), describe_hdf5(), episode_files(), HDF5FormatError, _import_file(), import_hdf5(), _natural_key() (+6 more)

### Community 2 - "SourceSchema"
Cohesion: 0.21
Nodes (3): SourceSchema, PartWriter, save_schema()

### Community 3 - "Recorder"
Cohesion: 0.07
Nodes (9): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, RecorderStatus (+1 more)

### Community 4 - "Command line interface"
Cohesion: 0.09
Nodes (26): is_lerobot_dir(), default_field_map(), find_dataset_dir(), _flatten_features(), _flatten_values(), is_rlds_dir(), RLDSFormatError, RLDSSource (+18 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.14
Nodes (27): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+19 more)

### Community 6 - "CI workflow"
Cohesion: 0.11
Nodes (28): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, jobs, c01-offline-wheel, lerobot-reference, oldest-deps (+20 more)

### Community 7 - "lerobot.py"
Cohesion: 0.12
Nodes (17): base_meta(), coerce_or_issue(), content_hash(), episode_id_for(), features_hash(), ImportIssue, ImportReport, remember_field_map() (+9 more)

### Community 8 - "import_lerobot"
Cohesion: 0.05
Nodes (39): default_field_map(), _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream(), _hf_type(), _import_episode() (+31 more)

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.21
Nodes (9): fake_arm_steps(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts(), test_rollout_requires_policy(), test_schema_file_persisted(), test_try_log_latency_p99() (+1 more)

### Community 10 - "Dataset"
Cohesion: 0.20
Nodes (16): Dataset, evaluate(), group_splits(), pin_splits(), pinned_splits(), revoked_ids(), history(), latest() (+8 more)

### Community 11 - "Snapshot verification and diff"
Cohesion: 0.23
Nodes (6): diff(), require_available(), Snapshot, verify(), _any_schema(), _build_index()

### Community 12 - "TrainingRun"
Cohesion: 0.06
Nodes (15): Batch, _ckpt(), collate_numpy(), collate_torch(), EpochView, gen(), _get(), _Index (+7 more)

### Community 13 - "HDF5 importer tests"
Cohesion: 0.29
Nodes (11): make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order(), test_reimport_is_idempotent() (+3 more)

### Community 14 - ".check_episode"
Cohesion: 0.12
Nodes (5): Episode, EpisodeCheck, Issue, _order(), _evaluate_one()

### Community 15 - "robotdata_sdk/__init__.py"
Cohesion: 0.19
Nodes (7): Admission, build_rows(), _choose_schema(), PublishError, _row_for(), SnapshotUnavailable, _sort_key()

### Community 16 - "numpy"
Cohesion: 0.15
Nodes (15): arm_schema(), run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two(), test_stream_end_is_visible() (+7 more)

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.23
Nodes (7): greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails()

### Community 18 - "pytest"
Cohesion: 0.19
Nodes (10): by_file(), test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes(), test_export_skips_excluded(), test_finds_dataset_and_structure(), test_import_semantics(), test_keep_last_action_is_a_new_revision(), test_needs_fps_and_image_decision(), test_not_rlds() (+2 more)

### Community 19 - "quality.py"
Cohesion: 0.12
Nodes (14): _append(), decide(), _decisions_dir(), Interval, intervention_rows(), interventions(), last_decision(), load_rule() (+6 more)

### Community 20 - "Layout"
Cohesion: 0.20
Nodes (3): write_imported_episode(), recover_incomplete(), Layout

### Community 21 - "main"
Cohesion: 0.17
Nodes (12): main(), test_doctor_runs(), test_not_an_archive(), test_scan_and_verify(), test_verify_flags_tampering(), test_cli_scan_import_export(), test_cli_review_publish_snapshots(), record() (+4 more)

### Community 22 - "c01_offline.py"
Cohesion: 0.07
Nodes (7): TinyRlds, name, on, pull_request, push, branches, test_core_never_opens_sockets()

### Community 25 - "import_rlds"
Cohesion: 0.11
Nodes (7): schema_from_map(), import_rlds(), _spec(), FieldSpec, infer_from_gym_spaces(), spec(), SchemaError

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 198 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `training.py`, `hdf5.py`, `SourceSchema`, `Command line interface`, `M2 acceptance tests (C05-C07, C10)`, `lerobot.py`, `import_lerobot`, `Snapshot verification and diff`, `TrainingRun`, `.check_episode`, `robotdata_sdk/__init__.py`, `quality.py`, `Layout`?**
  _High betweenness centrality (0.085) - this node is a cross-community bridge._
- **Are the 28 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `_open()`) actually correct?**
  _`Dataset` has 28 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `training.py` be split into smaller, more focused modules?**
  _Cohesion score 0.07853107344632769 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `training.py`, `hdf5.py`, `Recorder`, `lerobot.py`, `import_lerobot`, `Recorder acceptance tests (C01, C02, C08)`, `Dataset`, `Snapshot verification and diff`, `TrainingRun`, `robotdata_sdk/__init__.py`, `numpy`, `Layout`, `import_rlds`?**
  _High betweenness centrality (0.081) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `hdf5.py` be split into smaller, more focused modules?**
  _Cohesion score 0.1471264367816092 - nodes in this community are weakly interconnected._