# Graph Report - robotdata-sdk  (2026-12-22)

## Corpus Check
- 46 files · ~36,380 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 7 file(s) not represented in the graph (top: (none) 3, .parquet 3, .tfrecord-00000-of-00001 1)

## Summary
- 855 nodes · 2619 edges · 25 communities (21 shown, 4 thin omitted)
- Extraction: 90% EXTRACTED · 10% INFERRED · 0% AMBIGUOUS · INFERRED: 253 edges (avg confidence: 0.87)
- Token cost: 0 input · 0 output

## Graph Freshness
- Built from commit: `1d0fc8fc`
- Run `git rev-parse HEAD` and compare to check if the graph is stale.
- Run `graphify update .` after code changes (no API cost).

## Community Hubs (Navigation)
- _Lock
- test_hdf5.py
- Recorder
- Command line interface
- M2 acceptance tests (C05-C07, C10)
- CI workflow
- rlds.py
- lerobot.py
- Recorder acceptance tests (C01, C02, C08)
- Dataset
- Snapshot verification and diff
- TrainingRun
- sync.py
- .check_episode
- .from_dict
- Gymnasium wrapper tests
- quality.py
- SourceSchema
- test_rlds.py
- Admission
- Project root
- publish
- test_auto.py

## God Nodes (most connected - your core abstractions)
1. `Dataset` - 58 edges
2. `SourceSchema` - 43 edges
3. `Layout` - 39 edges
4. `import_lerobot()` - 39 edges
5. `export_lerobot()` - 38 edges
6. `import_rlds()` - 37 edges
7. `import_hdf5()` - 35 edges
8. `Recorder` - 34 edges
9. `record()` - 30 edges
10. `read_json()` - 29 edges

## Surprising Connections (you probably didn't know these)
- `test_changed_tfrecord_quarantine_not_needed_but_import_record_hashes()` --calls--> `import_rlds()`  [INFERRED]
  tests/test_rlds.py → src/robotdata_sdk/adapters/rlds.py
- `test_diff_and_revert()` --calls--> `history()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/snapshots.py
- `test_publish_is_idempotent()` --calls--> `build_rows()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/snapshots.py
- `test_c10_microbatches_cancel_mask_export()` --calls--> `export_lerobot()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/adapters/lerobot.py
- `test_cli_review_publish_snapshots()` --calls--> `main()`  [INFERRED]
  tests/test_m2.py → src/robotdata_sdk/cli/__init__.py

## Import Cycles
- None detected.

## Communities (25 total, 4 thin omitted)

### Community 1 - "test_hdf5.py"
Cohesion: 0.29
Nodes (11): make_dir(), test_changed_file_is_quarantined(), test_cli(), test_defective_files(), test_external_links_are_refused(), test_import_values_and_cameras_in_place(), test_natural_file_order(), test_reimport_is_idempotent() (+3 more)

### Community 3 - "Recorder"
Cohesion: 0.06
Nodes (11): AutoRecorder, MotionProfile, SegmentProfile, RecordingWrapper, wrap(), _OpenEpisode, Recorder, infer_from_gym_spaces() (+3 more)

### Community 4 - "Command line interface"
Cohesion: 0.11
Nodes (30): is_lerobot_dir(), build_parser(), cmd_decide(), cmd_diff(), cmd_doctor(), cmd_export(), cmd_import(), cmd_publish() (+22 more)

### Community 5 - "M2 acceptance tests (C05-C07, C10)"
Cohesion: 0.15
Nodes (29): corrupt(), record(), record_without_end(), run_epoch(), test_c05_growing_dataset(), test_c06_resume_after_40(), test_c06_workers_give_same_batches(), test_c07_exclusions_keep_working_version() (+21 more)

### Community 6 - "CI workflow"
Cohesion: 0.08
Nodes (33): runs-on, steps, HF_HUB_OFFLINE, TF_CPP_MIN_LOG_LEVEL, jobs, c01-offline-wheel, lerobot-reference, oldest-deps (+25 more)

### Community 7 - "rlds.py"
Cohesion: 0.05
Nodes (44): base_meta(), check_time(), coerce_or_issue(), content_hash(), episode_id_for(), features_hash(), ImportIssue, ImportReport (+36 more)

### Community 8 - "lerobot.py"
Cohesion: 0.05
Nodes (37): default_field_map(), _episode_end(), export_lerobot(), ExportError, ExportReport, _find_stream(), _hf_type(), _import_episode() (+29 more)

### Community 9 - "Recorder acceptance tests (C01, C02, C08)"
Cohesion: 0.18
Nodes (9): fake_arm_steps(), test_clock_running_backwards_is_excluded(), test_c08_crash_keeps_durable_parts(), test_c08_overflow_losses_match_counter(), test_long_episode_rotates_parts(), test_restart_same_id_no_duplicate_and_new_start_interrupts(), test_rollout_requires_policy(), test_try_log_latency_p99() (+1 more)

### Community 10 - "Dataset"
Cohesion: 0.13
Nodes (19): Dataset, evaluate(), group_splits(), pin_splits(), pinned_splits(), revoked_ids(), _choose_schema(), latest() (+11 more)

### Community 11 - "Snapshot verification and diff"
Cohesion: 0.17
Nodes (5): diff(), require_available(), Snapshot, SnapshotUnavailable, verify()

### Community 12 - "TrainingRun"
Cohesion: 0.06
Nodes (18): Batch, _ckpt(), collate_numpy(), collate_torch(), epoch_order(), EpochView, gen(), _expand() (+10 more)

### Community 13 - "sync.py"
Cohesion: 0.07
Nodes (23): cmd_sync(), _json(), SyncClient, SyncConflict, SyncReport, Transient, client(), Fake (+15 more)

### Community 14 - ".check_episode"
Cohesion: 0.13
Nodes (5): Episode, Issue, _order(), _any_schema(), _build_index()

### Community 16 - ".from_dict"
Cohesion: 0.22
Nodes (5): arm_schema(), test_schema_file_persisted(), test_bad_schema(), test_schema_hash_changes_with_units(), test_schema_hash_is_stable_and_order_independent()

### Community 17 - "Gymnasium wrapper tests"
Cohesion: 0.17
Nodes (10): greedy(), ReachEnv, test_c02_twenty_attempts(), test_cartpole_discrete_schema_inferred(), test_env_return_values_unchanged(), test_reset_mid_episode_marks_interrupted(), test_step_before_reset_fails(), test_coerce_copies_input() (+2 more)

### Community 19 - "quality.py"
Cohesion: 0.11
Nodes (15): admit(), _append(), decide(), _decisions_dir(), episode_facts(), EpisodeFacts, _evaluate_one(), Interval (+7 more)

### Community 20 - "SourceSchema"
Cohesion: 0.05
Nodes (17): EpisodeCheck, _archive_bytes(), RecorderStatus, recover_incomplete(), SourceSchema, _approx_row_bytes(), Layout, PartInfo (+9 more)

### Community 22 - "test_rlds.py"
Cohesion: 0.05
Nodes (16): TinyRlds, test_core_never_opens_sockets(), hdf5_two_good_one_broken(), lerobot_two_good_one_broken(), run_all(), test_c03(), src(), by_file() (+8 more)

### Community 23 - "Admission"
Cohesion: 0.28
Nodes (6): Admission, build_rows(), make_row(), _row_for(), _sort_key(), sort_rows()

### Community 30 - "publish"
Cohesion: 0.24
Nodes (7): load_rule(), Rule, save_rule(), composition_hash(), snapshot_manifest(), sha256_bytes(), utc_now_iso()

### Community 32 - "test_auto.py"
Cohesion: 0.31
Nodes (8): run(), stream(), test_brief_twitch_is_not_a_start(), test_jitter_below_threshold_starts_nothing(), test_quota_warns_stops_records_loss_and_resumes(), test_segments_share_session_and_stay_in_review(), test_short_pause_one_attempt_long_pause_two(), test_stream_end_is_visible()

## Knowledge Gaps
- **1 isolated node(s):** `robotdata-sdk`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 223 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `Dataset` connect `Dataset` to `Command line interface`, `M2 acceptance tests (C05-C07, C10)`, `rlds.py`, `lerobot.py`, `Snapshot verification and diff`, `TrainingRun`, `.check_episode`, `quality.py`, `SourceSchema`, `Admission`, `publish`?**
  _High betweenness centrality (0.082) - this node is a cross-community bridge._
- **Are the 4 inferred relationships involving `Dataset` (e.g. with `export_lerobot()` and `SourceSchema`) actually correct?**
  _`Dataset` has 4 INFERRED edges - model-reasoned connections that need verification._
- **What connects `robotdata-sdk` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `Recorder` be split into smaller, more focused modules?**
  _Cohesion score 0.06398730830248546 - nodes in this community are weakly interconnected._
- **Why does `SourceSchema` connect `SourceSchema` to `Recorder`, `rlds.py`, `lerobot.py`, `Recorder acceptance tests (C01, C02, C08)`, `Dataset`, `TrainingRun`, `.check_episode`, `.from_dict`?**
  _High betweenness centrality (0.077) - this node is a cross-community bridge._
- **Are the 14 inferred relationships involving `SourceSchema` (e.g. with `base_meta()` and `coerce_or_issue()`) actually correct?**
  _`SourceSchema` has 14 INFERRED edges - model-reasoned connections that need verification._
- **Should `Command line interface` be split into smaller, more focused modules?**
  _Cohesion score 0.10963455149501661 - nodes in this community are weakly interconnected._