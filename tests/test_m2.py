"""M2: admission rules, snapshots, training journal (spec §11, §12, §14).

Acceptance: C05 (growing dataset), C06 (workers, resume), C07 (exclusions keep the working
version), C10 (micro-batches, cancelled step, mask, export). Parts of C04 (a changed source
blocks reading the old snapshot).
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from robotdata_sdk import (
    Dataset,
    PublishError,
    Recorder,
    Rule,
    RunError,
    SnapshotUnavailable,
    SourceSchema,
)
from robotdata_sdk.quality import interventions, target_mask

S = SourceSchema.from_dict({
    "name": "reach-v1",
    "observation": {"state": {"dtype": "float32", "shape": [3]}},
    "action": {"dtype": "float32", "shape": [2]},
})
S2 = SourceSchema.from_dict({
    "name": "reach-v2",
    "observation": {"state": {"dtype": "float32", "shape": [4]}},
    "action": {"dtype": "float32", "shape": [2]},
})


def record(root, n=1, *, steps=1, outcome="success", mode="train_rollout", split="train",
           origin_id=None, schema=S, source="sim", human=(), start=0):
    """n attempts of `steps` transitions plus the final observation (no action)."""
    ids = []
    dim = schema.observation["state"].shape[0]
    with Recorder.local(root, source=source, schema=schema) as rec:
        for e in range(n):
            ep = rec.start_episode("reach", mode=mode, split=split, origin_id=origin_id,
                                   policy_id="reach@1" if mode == "train_rollout" else None)
            for i in range(steps):
                by_human = i in human
                rec.try_log({"observation": np.full(dim, start + e + i / 100, np.float32),
                             "action_sent": np.full(2, i, np.float32),
                             "action_source": "human" if by_human else "policy",
                             "intervention": by_human}, t_ns=i * 100_000_000)
            rec.try_log({"observation": np.full(dim, start + e, np.float32), "is_last": True},
                        t_ns=steps * 100_000_000)
            rec.end_episode(outcome)
            ids.append(ep)
    return ids


def corrupt(root: Path, episode_id: str) -> None:
    part = root / Dataset.open(root).episode(episode_id).manifest["parts"][0]["path"]
    data = bytearray(part.read_bytes())
    data[len(data) // 2] ^= 0xFF
    part.write_bytes(bytes(data))


CRASH = textwrap.dedent("""
    import os, numpy as np
    from robotdata_sdk import Recorder, SourceSchema
    s = SourceSchema.from_dict({schema!r})
    rec = Recorder.local({root!r}, source="sim", schema=s)
    rec.start_episode("reach", mode="demonstration", episode_id="no-end")
    rec.try_log({{"observation": np.zeros(3, np.float32), "action_sent": np.zeros(2, np.float32)}})
    rec.flush()
    os._exit(1)
""")


def record_without_end(root: Path) -> None:
    code = CRASH.format(schema=S.to_dict(), root=str(root))
    assert subprocess.run([sys.executable, "-c", code]).returncode == 1


# --------------------------------------------------------------------------- §11 rules


def test_rule_reasons(tmp_path):
    demo = record(tmp_path, mode="demonstration", outcome="unknown")[0]
    ok = record(tmp_path)[0]
    unknown = record(tmp_path, outcome="unknown")[0]
    failed = record(tmp_path, outcome="failure")[0]
    ev = record(tmp_path, mode="eval")[0]
    adm = Dataset.open(tmp_path).admissions()
    assert adm[demo].decision == "eligible"        # demonstrations need no success signal
    assert adm[ok].decision == "eligible"
    assert (adm[unknown].decision, adm[unknown].reasons) == ("review", ["OUTCOME_UNKNOWN"])
    assert (adm[failed].decision, adm[failed].reasons) == ("excluded", ["FAILED_ATTEMPT"])
    assert (adm[ev].decision, adm[ev].reasons) == ("excluded", ["HOLDOUT"])
    assert all(a.file_state == "ready" for a in adm.values())  # file state kept apart


def test_rule_is_configurable(tmp_path):
    a = record(tmp_path, source="sim")[0]
    b = record(tmp_path, source="other")[0]
    ds = Dataset.open(tmp_path)
    ds.set_rule(Rule(allowed_sources=("sim",)))
    adm = ds.admissions()
    assert adm[a].decision == "eligible"
    assert adm[b].reasons == ["SOURCE_NOT_ALLOWED"]


def test_manual_decisions_are_separate_and_limited(tmp_path):
    unknown = record(tmp_path, outcome="unknown")[0]
    ev = record(tmp_path, mode="eval")[0]
    ds = Dataset.open(tmp_path)
    with pytest.raises(ValueError, match="reason"):
        ds.decide(unknown, "accept", "")
    ds.decide(unknown, "accept", "checked the video: success")
    ds.decide(ev, "accept", "please")
    adm = ds.admissions()
    assert adm[unknown].decision == "eligible" and adm[unknown].reasons == ["MANUAL_ACCEPT"]
    assert adm[unknown].manual["author"].startswith("local:")
    assert adm[ev].decision == "excluded"  # manual accept cannot override HOLDOUT
    assert adm[ev].manual["ignored_because"] == ["HOLDOUT"]
    assert (tmp_path / "decisions" / f"{unknown}.jsonl").exists()
    assert not list((tmp_path / "episodes" / unknown).glob("*decision*"))


def test_incomplete_cannot_be_approved(tmp_path):
    record_without_end(tmp_path)
    ds = Dataset.open(tmp_path)
    ds.decide("no-end", "accept", "looks fine")
    adm = ds.admissions()["no-end"]
    assert adm.decision is None and adm.file_state == "recording"


def test_interventions_and_target_mask(tmp_path):
    ep_id = record(tmp_path, steps=15, human=range(5, 10))[0]
    ep = Dataset.open(tmp_path).episode(ep_id)
    t = ep.read()
    iv = interventions(t, ep.meta)
    assert len(iv) == 1
    assert (iv[0].from_ns, iv[0].to_ns) == (500_000_000, 1_000_000_000)
    assert (iv[0].view_from_ns, iv[0].view_to_ns) == (0, 1_500_000_001)  # clipped at start
    mask = target_mask(t, ep.meta, "human_corrections")
    assert mask.tolist() == [False] * 5 + [True] * 5 + [False] * 6  # context is no target
    adm = Dataset.open(tmp_path).admissions()[ep_id]
    assert adm.decision == "review" and adm.reasons == ["CORRECTION_REVIEW"]
    assert adm.mask_kind == "human_corrections"


def test_no_label_no_intervention(tmp_path):
    ep_id = record(tmp_path, mode="demonstration", steps=5)[0]
    ep = Dataset.open(tmp_path).episode(ep_id)
    assert interventions(ep.read(), ep.meta) == []


# --------------------------------------------------------------------------- §12 snapshots


def test_publish_is_idempotent(tmp_path):
    record(tmp_path, n=3)
    ds = Dataset.open(tmp_path)
    a = ds.publish()
    b = ds.publish()
    assert a.created and not b.created and a.snapshot.id == b.snapshot.id
    # the composition hash ignores creation time and author: recomputing it gives the same
    from robotdata_sdk.snapshots import build_rows, composition_hash
    m = a.snapshot.manifest
    rows, _, target = build_rows(ds, ds.rule)
    assert composition_hash(rows, target, ds.rule, m["transform_hash"],
                            m["normalization_hash"]) == m["composition_hash"]
    c = ds.publish(author="someone else", reason="again")
    assert c.snapshot.id == a.snapshot.id and not c.created


def test_manifest_contents(tmp_path):
    record(tmp_path, n=2, steps=3)
    snap = Dataset.open(tmp_path).publish().snapshot
    m = snap.manifest
    for key in ("snapshot_id", "dataset_id", "parent_id", "schema_version", "created_at",
                "author", "reason", "schema_hash", "rule_revision", "transform_hash",
                "normalization_hash", "eval_snapshot_id", "adapter_version", "sampling",
                "composition_hash"):
        assert key in m, key
    row = m["rows"][0]
    for key in ("origin_id", "episode_id", "revision", "from_ns", "to_ns", "files", "mask"):
        assert key in row, key
    assert row["mask"]["targets"] == 3 and len(row["files"][0]["sha256"]) == 64
    assert m["rows"] == sorted(m["rows"], key=lambda r: (r["origin_id"], r["revision"],
                                                          r["episode_id"], r["from_ns"]))


def test_empty_train_keeps_working_version(tmp_path):
    ids = record(tmp_path, n=2)
    ds = Dataset.open(tmp_path)
    first = ds.publish().snapshot
    for i in ids:
        ds.revoke(i, "consent withdrawn")
    res = ds.publish()
    assert "empty train" in res.message
    assert ds.snapshot().id == first.id


def test_first_publish_with_nothing_fails(tmp_path):
    record(tmp_path, outcome="unknown")
    with pytest.raises(PublishError):
        Dataset.open(tmp_path).publish()


def test_diff_and_revert(tmp_path):
    record(tmp_path, n=2)
    ds = Dataset.open(tmp_path)
    a = ds.publish().snapshot
    new = record(tmp_path, n=3, start=10)
    b = ds.publish().snapshot
    d = ds.diff(a.id, b.id)
    assert sorted(x["episode_id"] for x in d["added"]) == sorted(new)
    assert d["removed"] == [] and d["episodes"] == {"before": 2, "after": 5}
    ds.revert(a.id, "bad batch of data")
    assert ds.snapshot().id == a.id
    from robotdata_sdk.snapshots import history
    assert [h["event"] for h in history(ds)] == ["publish", "publish", "revert"]
    assert len(ds.snapshots()) == 2  # nothing deleted


def test_changed_source_blocks_old_snapshot(tmp_path):
    ids = record(tmp_path, n=3)
    ds = Dataset.open(tmp_path)
    snap = ds.publish().snapshot
    corrupt(tmp_path, ids[1])
    with ds.training_run("r1", mode="fixed", snapshot=snap.id) as run:
        with pytest.raises(SnapshotUnavailable) as e:
            run.begin_epoch(0)
    assert e.value.problems[0]["code"] == "HASH_MISMATCH"
    assert any(ev["event"] == "read_paused" for ev in run.events())
    with pytest.raises(SnapshotUnavailable):
        ds.revert(snap.id, "try")


def test_unreadable_file_is_excluded_not_fatal(tmp_path):
    """One file that cannot be opened at all must not stop the publication of the others."""
    record(tmp_path, n=2)
    bad = record(tmp_path, n=1, start=50)[0]
    part = tmp_path / Dataset.open(tmp_path).episode(bad).manifest["parts"][0]["path"]
    part.write_bytes(b"\0" * part.stat().st_size)
    ds = Dataset.open(tmp_path)
    res = ds.publish()
    assert res.not_ready[bad] == ["HASH_MISMATCH"]
    assert len(ds.snapshot().rows_for("train")) == 2


def test_c07_exclusions_keep_working_version(tmp_path):
    test_ep = record(tmp_path, n=1, split="test", start=50)[0]
    record(tmp_path, n=4)
    ds = Dataset.open(tmp_path)
    working = ds.publish().snapshot
    origin = ds.episode(test_ep).meta["origin_id"]
    assert ds.snapshot().rows_for("test")[0]["episode_id"] == test_ep

    fragment = record(tmp_path, n=1, split="train", origin_id=origin, start=50)[0]
    other_schema = record(tmp_path, n=1, schema=S2)[0]
    record_without_end(tmp_path)

    res = ds.publish()
    assert ds.snapshot().id == working.id  # the working version is kept
    assert res.excluded[fragment] == ["SPLIT_CONFLICT"]
    assert res.excluded[other_schema] == ["SCHEMA_MISMATCH"]
    assert res.not_ready["no-end"] == ["NOT_CLOSED"]
    train_ids = {r["episode_id"] for r in ds.snapshot().rows_for("train")}
    assert fragment not in train_ids and other_schema not in train_ids


# --------------------------------------------------------------------------- §14 training


def run_epoch(run, epoch, batch_size=10, stop_after=None):
    view = run.begin_epoch(epoch)
    seen, done = [], 0
    for batch in view.batches(batch_size):
        run.report(batch.ids)
        seen += batch.ids
        done += len(batch.ids)
        if stop_after is not None and done >= stop_after:
            return view, seen
    run.end_epoch(epoch)
    return view, seen


def test_c05_growing_dataset(tmp_path):
    record(tmp_path, n=100)  # one sample per attempt
    ds = Dataset.open(tmp_path)
    ds.publish()

    with ds.training_run("follow", mode="follow_latest", seed=7) as fol, \
            ds.training_run("fixed", mode="fixed", seed=7) as fix:
        v_fol = fol.begin_epoch(0)
        v_fix = fix.begin_epoch(0)
        it = v_fol.batches(10)
        seen = []
        for _ in range(4):  # position 40 of 100
            b = next(it)
            fol.report(b.ids)
            seen += b.ids
        record(tmp_path, n=8, start=1000)
        record(tmp_path, n=1, outcome="failure", start=2000)
        bad = record(tmp_path, n=1, start=3000)[0]
        corrupt(tmp_path, bad)
        assert len(Dataset.open(tmp_path)) == 110
        for b in it:
            fol.report(b.ids)
            seen += b.ids
        fol.end_epoch(0)
        assert len(seen) == 100 and len(v_fix) == 100  # the current pass keeps 100
        for b in v_fix.batches(25):
            fix.report(b.ids)
        fix.end_epoch(0)

        _, seen1 = run_epoch(fol, 1)
        _, fixed1 = run_epoch(fix, 1)
    assert len(seen1) == 108
    assert len(fixed1) == 100
    assert len(Dataset.open(tmp_path)) == 110  # reading creates no attempts


def test_fixed_order_is_reproducible(tmp_path):
    record(tmp_path, n=30, steps=2)
    ds = Dataset.open(tmp_path)
    snap = ds.publish().snapshot.id
    orders = []
    for name, seed in (("a", 3), ("b", 3), ("c", 4)):
        with ds.training_run(name, mode="fixed", seed=seed, snapshot=snap) as run:
            orders.append(run.begin_epoch(0).ids)
    assert orders[0] == orders[1] and orders[0] != orders[2]
    assert sorted(orders[0]) == sorted(orders[2]) and len(set(orders[0])) == 60


def test_c06_resume_after_40(tmp_path):
    record(tmp_path, n=20, steps=5)  # 100 samples
    ds = Dataset.open(tmp_path)
    ds.publish()
    with pytest.raises(KeyboardInterrupt):
        with ds.training_run("exp", mode="follow_latest", seed=42) as run:
            view = run.begin_epoch(0)
            full_order = list(view.ids)
            n = 0
            for b in view.batches(10):
                run.report(b.ids)
                n += len(b.ids)
                if n == 40:
                    raise KeyboardInterrupt  # trainer stops
    record(tmp_path, n=5, start=500)  # a newer snapshot appears meanwhile
    ds.publish()
    with ds.training_run("exp", mode="follow_latest", seed=42, resume=True) as run2:
        view2 = run2.begin_epoch(0)
        assert view2.snapshot_id == view.snapshot_id  # finish the old version
        assert view2.ids == full_order[40:] and len(view2.ids) == 60
        for b in view2.batches(10):
            run2.report(b.ids)
        run2.end_epoch(0)
        assert run2.usage()["samples"] == 100 and run2.usage()["uses"] == 100
        assert run2.begin_epoch(1).snapshot_id != view.snapshot_id  # then move on


def test_c06_workers_give_same_batches(tmp_path):
    pytest.importorskip("torch")
    record(tmp_path, n=20, steps=5)
    ds = Dataset.open(tmp_path)
    snap = ds.publish().snapshot.id
    out = {}
    for name, w, ctx in (("w0", 0, None), ("w2", 2, None), ("w2spawn", 2, "spawn")):
        kw = {"multiprocessing_context": ctx} if ctx else {}
        with ds.training_run(name, mode="fixed", seed=1, snapshot=snap) as run:
            view = run.begin_epoch(0)
            ids = []
            for b in view.torch_loader(batch_size=8, num_workers=w, **kw):
                assert b.observation["state"].shape[1:] == (3,)
                ids.append(tuple(b.ids))
            out[name] = ids
    assert out["w0"] == out["w2"] == out["w2spawn"]
    out[0] = out["w0"]
    flat = [i for b in out[0] for i in b]
    assert len(flat) == len(set(flat)) == 100  # full pass without replacement, no duplicates


def test_c10_microbatches_cancel_mask_export(tmp_path):
    from robotdata_sdk.adapters.lerobot import ExportError, export_lerobot

    corr = record(tmp_path, steps=10, human=range(3, 6))[0]   # 3 human targets, 7 context
    record(tmp_path, n=2, steps=5, start=10)
    ds = Dataset.open(tmp_path)
    ds.decide(corr, "accept", "correction checked")
    snap = ds.publish().snapshot
    row = next(r for r in snap.rows if r["episode_id"] == corr)
    assert row["mask"] == {"kind": "human_corrections", "targets": 3, "hash": row["mask"]["hash"]}

    with ds.training_run("acc", mode="fixed", seed=0) as run:
        view = run.begin_epoch(0)
        batches = list(view.batches(4))  # 20 samples -> 5 batches
        run.report(batches[0].ids, {"optimizer_step": False})   # micro-batch 1
        run.report(batches[1].ids, {"optimizer_step": False})   # micro-batch 2
        run.report(batches[2].ids, {"optimizer_step": True})    # step: confirms 1+2+3
        run.report(batches[3].ids, {"optimizer_step": False})
        run.report(batches[4].ids, {"skipped": True})           # cancelled: confirms nothing
        run.end_epoch(0)
        usage = run.usage()
    confirmed = batches[0].ids + batches[1].ids + batches[2].ids
    mask = dict(zip([i for b in batches for i in b.ids],
                    [bool(m) for b in batches for m in b.mask], strict=True))
    expected = {i for i in confirmed if mask[i]}
    assert set(usage["by_id"]) == expected                       # only confirmed targets
    assert not any(i.startswith(corr) and not mask[i] for i in usage["by_id"])  # no context
    assert sum(mask[i] for i in mask if i.startswith(corr)) == 3

    with pytest.raises(ExportError) as e:
        export_lerobot(tmp_path, tmp_path / "out", snapshot=snap.id, fps=10)
    assert e.value.code == "MASK_UNSUPPORTED" and e.value.episodes == [corr]
    assert not (tmp_path / "out").exists()


def test_checkpoint_rollback(tmp_path):
    record(tmp_path, n=10, steps=4)
    ds = Dataset.open(tmp_path)
    ds.publish()
    with ds.training_run("ck", mode="fixed", seed=0) as run:
        view = run.begin_epoch(0)
        order = list(view.ids)
        it = view.batches(5)
        for k in range(4):
            run.report(next(it).ids)
            if k == 1:
                run.checkpoint(tmp_path / "ckpt-10.pt")
        assert run.usage()["samples"] == 20
    with ds.training_run("ck", mode="fixed", seed=0, resume=True) as run2:
        run2.resume_from_checkpoint()  # weights were restored from the older checkpoint
        assert run2.usage()["samples"] == 10
        view2 = run2.begin_epoch(0)
        assert view2.ids == order[10:]


def test_revocation_stops_reading(tmp_path):
    ids = record(tmp_path, n=5)
    ds = Dataset.open(tmp_path)
    snap = ds.publish().snapshot.id
    ds.revoke(ids[2], "consent withdrawn")
    with ds.training_run("rv", mode="fixed", snapshot=snap) as run:
        with pytest.raises(SnapshotUnavailable) as e:
            run.begin_epoch(0)
    assert e.value.problems[0]["code"] == "REVOKED"


def test_incompatible_latest_needs_decision(tmp_path):
    record(tmp_path, n=3)
    ds = Dataset.open(tmp_path)
    first = ds.publish().snapshot
    with ds.training_run("compat", mode="follow_latest", seed=0, auto_publish=False) as run:
        run_epoch(run, 0)
        record(tmp_path, n=3, schema=S2, source="sim2")
        other = ds.publish(schema_hash=S2.schema_hash).snapshot
        with pytest.warns(UserWarning, match="schema_hash"):
            v = run.begin_epoch(1)
        assert v.snapshot_id == first.id
        run.end_epoch(1)
        run.accept_snapshot(other.id, "new joint order agreed")
        assert run.begin_epoch(2).snapshot_id == other.id


def test_run_ids_are_protected(tmp_path):
    record(tmp_path, n=2)
    ds = Dataset.open(tmp_path)
    ds.publish()
    with ds.training_run("x", mode="fixed"):
        pass
    with pytest.raises(RunError, match="exists"):
        ds.training_run("x", mode="fixed")
    with pytest.raises(RunError, match="same mode"):
        ds.training_run("x", mode="follow_latest", resume=True)


def test_cli_review_publish_snapshots(tmp_path, capsys):
    from robotdata_sdk.cli import main

    record(tmp_path, n=3)
    unknown = record(tmp_path, outcome="unknown")[0]
    assert main(["review", str(tmp_path)]) == 0
    assert "OUTCOME_UNKNOWN" in capsys.readouterr().out
    assert main(["publish", str(tmp_path)]) == 0
    assert "train 3" in capsys.readouterr().out
    assert main(["decide", str(tmp_path), unknown[:8], "accept", "--reason", "video ok"]) == 0
    assert "MANUAL_ACCEPT" in capsys.readouterr().out
    assert main(["publish", str(tmp_path)]) == 0
    assert "+1 / -0" in capsys.readouterr().out
    assert main(["snapshots", str(tmp_path), "--history"]) == 0
    assert capsys.readouterr().out.count("snap-") >= 4


def test_flags_in_a_demonstration_keep_all_targets(tmp_path):
    ep_id = record(tmp_path, mode="demonstration", steps=6, human=range(2, 4))[0]
    adm = Dataset.open(tmp_path).admissions()[ep_id]
    assert adm.decision == "eligible" and adm.mask_kind == "actions"


def test_clock_running_backwards_is_excluded(tmp_path):
    with Recorder.local(tmp_path, source="sim", schema=S) as rec:
        ep = rec.start_episode("reach", mode="demonstration")
        for t in (0, 100, 50, 200):
            rec.try_log({"observation": np.zeros(3, np.float32),
                         "action_sent": np.zeros(2, np.float32)}, t_ns=t)
        rec.end_episode("success")
    ds = Dataset.open(tmp_path)
    ds.decide(ep, "accept", "looks fine")
    adm = ds.admissions()[ep]
    assert adm.decision == "excluded" and adm.reasons == ["BAD_CLOCK"]
