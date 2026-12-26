"""Training on a growing dataset with a provable journal (spec §13, §14).

Reading modes
    fixed          one snapshot for the whole run; same seed -> same samples in the same order
    follow_latest  before each epoch the coordinator asks for a compatible latest, pins its id
                   and rebuilds the loader; all workers get the same composition

What the journal proves (runs/<run_id>/journal.jsonl, append-only, fsync per event)
    included  the row is in the snapshot manifest of the epoch
    read      the sample was handed out by the loader (logged when the batch reaches the
              trainer, so prefetching never advances anything)
    used      ``run.report`` confirmed an optimizer step for it; micro-batches are merged
              until the step, skipped steps and masked actions are never counted

Samples are steps that carry an action inside the snapshot's [from, to) range. Each comes
with ``mask``: True only for training targets (for operator corrections, only confirmed human
actions inside the intervention). The trainer must apply the mask in its loss.

Resume: ``ds.training_run(run_id, resume=True)`` re-checks the snapshot's hashes, drops
confirmations after the restore point and finishes the interrupted epoch on the same snapshot
and order, even if a newer snapshot exists.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow.parquet as pq

from robotdata_sdk._util import (
    atomic_write_json,
    canonical_json,
    read_json,
    sha256_bytes,
    sha256_file,
    utc_now_iso,
)
from robotdata_sdk._version import __version__
from robotdata_sdk.quality import mask_hash, target_mask
from robotdata_sdk.schema import SourceSchema
from robotdata_sdk.snapshots import (
    PublishError,
    Snapshot,
    SnapshotUnavailable,
    latest,
    load,
    publish,
    require_available,
)
from robotdata_sdk.storage import STEPS_STREAM

if TYPE_CHECKING:
    from robotdata_sdk.dataset import Dataset

MODES = ("fixed", "follow_latest")


class RunError(RuntimeError):
    pass


# --------------------------------------------------------------------------- samples


def sample_id(episode_id: str, seq: int) -> str:
    return f"{episode_id}:{seq}"


def parse_sample_id(sid: str) -> tuple[str, int]:
    ep, seq = sid.rsplit(":", 1)
    return ep, int(seq)


@dataclass
class _Index:
    """Samples of one split of a snapshot, in manifest order, with their target flags."""
    ids: list[str]
    mask: dict[str, bool]
    schema: SourceSchema


def _build_index(ds: Dataset, snap: Snapshot, split: str) -> _Index:
    ids: list[str] = []
    mask: dict[str, bool] = {}
    schema = None
    for row in snap.rows_for(split):
        ep = ds.episode(row["episode_id"])
        if schema is None:
            schema = ds.schema_for(ep.meta["source_id"], ep.meta["schema_hash"])
        table = ep.read(columns=["seq", "t_ns", "action_sent", "action_source", "intervention"])
        t = np.asarray(table["t_ns"].to_pylist(), dtype=np.int64)
        seqs = table["seq"].to_pylist()
        full = target_mask(table, ep.meta, row["mask"]["kind"])
        in_range = np.nonzero((t >= row["from_ns"]) & (t < row["to_ns"]))[0]
        if mask_hash(full[in_range]) != row["mask"]["hash"]:
            raise SnapshotUnavailable(f"action mask of {row['episode_id']} no longer matches "
                                      "the snapshot", [{"code": "MASK_MISMATCH",
                                                        "episode_id": row["episode_id"]}])
        actions = table["action_sent"].to_pylist()
        for i in in_range:
            if actions[i] is None:
                continue  # final observation rows carry no action: never a sample
            sid = sample_id(row["episode_id"], seqs[i])
            ids.append(sid)
            mask[sid] = bool(full[i])
    if schema is None:
        schema = _any_schema(ds, snap)
    return _Index(ids, mask, schema)


def _any_schema(ds: Dataset, snap: Snapshot) -> SourceSchema | None:
    for r in snap.rows:
        meta = ds.episode(r["episode_id"]).meta
        return ds.schema_for(meta["source_id"], meta["schema_hash"])
    return None


def epoch_order(ids: list[str], seed: int, epoch: int, composition_hash: str) -> list[str]:
    """Deterministic shuffle: same seed, epoch and snapshot -> same order everywhere."""
    h = hashlib.sha256(f"{seed}:{epoch}:{composition_hash}".encode()).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(h[:16], "big")))
    perm = rng.permutation(len(ids))
    return [ids[i] for i in perm]


class SampleReader:
    """Map-style access to samples by id. Picklable: each worker keeps its own cache."""

    def __init__(self, root: Path, ids: list[str], mask: dict[str, bool], schema: SourceSchema,
                 cameras: tuple[str, ...] = (), image_size: tuple[int, int] | None = None,
                 max_age_ns: int = 50_000_000):
        self.cameras, self.image_size, self.max_age_ns = cameras, image_size, max_age_ns
        self._size: dict[str, tuple[int, int]] = {}
        self.root = Path(root)
        self.ids = list(ids)
        self.mask = {i: mask[i] for i in self.ids}
        self.schema = schema
        self._cache: dict[str, dict[str, Any]] = {}

    def __getstate__(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["_cache"] = {}  # open video files do not travel to a worker
        return d

    def __len__(self) -> int:
        return len(self.ids)

    def _episode(self, episode_id: str) -> dict[str, Any]:
        if episode_id not in self._cache:
            if len(self._cache) > (8 if self.cameras else 64):
                old = self._cache.pop(next(iter(self._cache)))
                for v in old.get("_cams", {}).values():
                    v.close()
            m = json.loads((self.root / "episodes" / episode_id / "manifest.json").read_bytes())
            cols = ["seq", "t_ns", "action_sent", *self.schema.obs_columns()]
            tables = [pq.read_table(self.root / p["path"], columns=cols) for p in m["parts"]
                      if p["stream_id"] == STEPS_STREAM]
            data: dict[str, Any] = {}
            for c in cols:
                data[c] = [v for t in tables for v in t[c].to_pylist()]
            data["_row"] = {s: i for i, s in enumerate(data["seq"])}
            if self.cameras:
                from robotdata_sdk.dataset import Dataset
                have = Dataset(self.root).episode(episode_id).cameras
                data["_cams"] = {c: have[c].keep_open(self.image_size)
                                 for c in self.cameras if c in have}
            self._cache[episode_id] = data
        return self._cache[episode_id]

    def __getitem__(self, i: int) -> dict[str, Any]:
        sid = self.ids[i]
        ep_id, seq = parse_sample_id(sid)
        data = self._episode(ep_id)
        r = data["_row"][seq]
        obs = {}
        for k, spec in self.schema.observation.items():
            obs[k] = np.asarray(data[f"observation.{k}"][r], dtype=spec.dtype).reshape(spec.shape)
        a = self.schema.action
        more = {}
        if self.cameras:
            more["images"], more["image_mask"] = self._pictures(data, data["t_ns"][r])
        return {**more, "id": sid, "observation": obs, "t_ns": data["t_ns"][r],
                "action": np.asarray(data["action_sent"][r], dtype=a.dtype).reshape(a.shape),
                "mask": self.mask[sid]}


    def _pictures(self, data: dict[str, Any], t_ns: int) -> tuple[dict, dict]:
        """The last frame not later than the step; too old or missing: zeros and mask False."""
        images, ok = {}, {}
        for c in self.cameras:
            v = data["_cams"].get(c)
            img = v.frames([t_ns], "last", self.max_age_ns)[0].image if v else None
            if img is not None:
                self._size.setdefault(c, img.shape[:2])
                if img.shape[:2] != self._size[c]:
                    raise RunError(f"camera {c} has pictures of different sizes; pass "
                                   "image_size=(height, width)")
            size = self.image_size or self._size.get(c) or \
                ((v.height, v.width) if v and v.height else None)
            if size is None:
                raise RunError(f"camera {c}: size unknown; pass image_size=(height, width)")
            images[c] = img if img is not None else np.zeros((*size, 3), np.uint8)
            ok[c] = img is not None
        return images, ok


@dataclass
class Batch:
    ids: list[str]
    observation: dict[str, Any]
    action: Any
    mask: Any
    t_ns: Any
    images: dict[str, Any] | None = None       # camera -> uint8 RGB (n, height, width, 3)
    image_mask: dict[str, Any] | None = None   # False: no frame recent enough, zeros instead

    def __len__(self) -> int:
        return len(self.ids)


def collate_numpy(samples: list[dict[str, Any]]) -> Batch:
    return Batch(ids=[s["id"] for s in samples],
                 observation={k: np.stack([s["observation"][k] for s in samples])
                              for k in samples[0]["observation"]},
                 action=np.stack([s["action"] for s in samples]),
                 mask=np.asarray([s["mask"] for s in samples], dtype=bool),
                 t_ns=np.asarray([s["t_ns"] for s in samples], dtype=np.int64),
                 images={c: np.stack([s["images"][c] for s in samples])
                         for c in samples[0]["images"]} if "images" in samples[0] else None,
                 image_mask={c: np.asarray([s["image_mask"][c] for s in samples], dtype=bool)
                             for c in samples[0]["images"]} if "images" in samples[0] else None)


def collate_torch(samples: list[dict[str, Any]]) -> Batch:
    import torch

    b = collate_numpy(samples)
    return Batch(ids=b.ids, observation={k: torch.from_numpy(v) for k, v in b.observation.items()},
                 action=torch.from_numpy(b.action), mask=torch.from_numpy(b.mask),
                 t_ns=torch.from_numpy(b.t_ns),
                 images=b.images and {k: torch.from_numpy(v) for k, v in b.images.items()},
                 image_mask=b.image_mask and {k: torch.from_numpy(v)
                                              for k, v in b.image_mask.items()})


# --------------------------------------------------------------------------- epochs


class EpochView:
    """The samples of one epoch from one pinned snapshot, starting at the restore position."""

    def __init__(self, run: TrainingRun, epoch: int, snap: Snapshot, index: _Index,
                 order: list[str], position: int):
        self.run = run
        self.epoch = epoch
        self.snapshot = snap
        self.order = order
        self.position = position
        self._reader = SampleReader(run.ds.root, order[position:], index.mask, index.schema,
                                    run.cameras, run.image_size, snap.manifest["rule"].get(
                                        "max_frame_age_ms", 50) * 1_000_000)

    @property
    def snapshot_id(self) -> str:
        return self.snapshot.id

    @property
    def ids(self) -> list[str]:
        """Sample ids still to be read this epoch, in order."""
        return self.order[self.position:]

    def __len__(self) -> int:
        return len(self.order) - self.position

    def _logged(self, it: Iterator[Batch]) -> Iterator[Batch]:
        for batch in it:
            self.run._read(self.epoch, batch.ids)
            yield batch

    def batches(self, batch_size: int = 32) -> Iterator[Batch]:
        """Batches as numpy arrays (no PyTorch needed)."""
        def gen() -> Iterator[Batch]:
            for start in range(0, len(self._reader), batch_size):
                yield collate_numpy([self._reader[i] for i in
                                     range(start, min(start + batch_size, len(self._reader)))])
        return self._logged(gen())

    def torch_loader(self, batch_size: int = 32, num_workers: int = 0, **kwargs: Any
                     ) -> Iterator[Batch]:
        """A torch DataLoader over this epoch's samples in the pinned order.

        Shuffling is done by the run (seed + epoch + snapshot), so the loader itself never
        shuffles; with any number of workers the batches and their order are the same."""
        try:
            import torch.utils.data as tud
        except ImportError as e:  # pragma: no cover
            raise ImportError("torch_loader needs: pip install 'robotdata-sdk[torch]'") from e
        if kwargs.pop("shuffle", False):
            raise ValueError("the run already fixes the order; shuffle must stay False")
        loader = tud.DataLoader(self._reader, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, collate_fn=collate_torch, **kwargs)
        return self._logged(iter(loader))


# --------------------------------------------------------------------------- runs


class TrainingRun:
    def __init__(self, ds: Dataset, run_id: str, *, mode: str = "fixed", seed: int = 0,
                 snapshot_id: str | None = None, resume: bool = False,
                 auto_publish: bool = True, config: dict[str, Any] | None = None,
                 code_ref: str | None = None, split: str = "train",
                 cameras: Iterable[str] = (), image_size: tuple[int, int] | None = None,
                 _info: dict[str, Any] | None = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.ds = ds
        self.cameras = tuple(cameras)
        self.image_size = tuple(image_size) if image_size else None
        if self.cameras:
            from robotdata_sdk.video import need_av
            need_av()
        self.run_id = run_id
        self.dir = ds.root / "runs" / run_id
        self.journal_path = self.dir / "journal.jsonl"
        self.split = split
        self.auto_publish = auto_publish
        self._pending: list[str] = []
        self._view: EpochView | None = None
        self._positions: dict[str, int] = {}
        self._confirmed_in_epoch: int = 0
        self._steps = 0  # optimizer steps, skipped ones included: numbers used in the journal
        self._reads = 0
        self._resume_epoch: int | None = None
        self._resume_snapshot: str | None = None
        self._resume_position = 0
        self._epoch_snapshots: dict[int, str] = {}
        self._next_epoch = 0
        self.resumed = resume
        if (self.dir / "run.json").exists():
            if not resume:
                raise RunError(f"run {run_id} already exists; pass resume=True to continue it")
            self.info = read_json(self.dir / "run.json")
            if self.info["mode"] != mode or self.info["seed"] != seed:
                raise RunError("resume must use the same mode and seed as the original run")
            _cut_torn_line(self.journal_path)
            self._restore()
        else:
            if resume:
                raise RunError(f"run {run_id} does not exist")
            self.dir.mkdir(parents=True, exist_ok=True)  # a start cut off before run.json
            cfg = config or {}
            self.info = {"run_id": run_id, "mode": mode, "seed": seed, "config": cfg,
                         "config_hash": sha256_bytes(canonical_json(cfg)), "code_ref": code_ref,
                         "sdk_version": __version__, "created_at": utc_now_iso(),
                         "pinned_snapshot_id": snapshot_id, **(_info or {})}
            atomic_write_json(self.dir / "run.json", self.info)
            self._event("run_start", mode=mode, seed=seed, snapshot_id=snapshot_id)
        self.mode = mode
        self.seed = seed

    # -- context -------------------------------------------------------------
    def __enter__(self) -> TrainingRun:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self._event("run_end")
        else:
            self._event("run_interrupted", error=f"{exc_type.__name__}: {exc}")

    # -- journal -------------------------------------------------------------
    def _event(self, event: str, **fields: Any) -> None:
        entry = {"event": event, "at_utc": utc_now_iso(), **fields}
        with open(self.journal_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def events(self) -> list[dict[str, Any]]:
        if not self.journal_path.exists():
            return []
        return [json.loads(line) for line in self.journal_path.read_text().splitlines() if line]

    def _read(self, epoch: int, ids: list[str]) -> None:
        self._event("read", epoch=epoch, number=self._reads, n=len(ids), ranges=_ranges(ids))
        self._reads += 1

    @property
    def next_epoch(self) -> int:
        """The epoch to continue from: ``for epoch in range(run.next_epoch, epochs)``."""
        return self._next_epoch

    def _check(self, snap: Snapshot) -> None:
        """Raise SnapshotUnavailable unless every file of the version is here and intact."""
        require_available(self.ds, snap)

    # -- snapshot choice -----------------------------------------------------
    def _first_snapshot(self) -> Snapshot | None:
        first = next((e for e in self.events() if e["event"] == "epoch_begin"), None)
        return load(self.ds, first["snapshot_id"]) if first else None

    def _choose(self, epoch: int) -> Snapshot:
        if self._resume_epoch == epoch and self._resume_snapshot:
            return load(self.ds, self._resume_snapshot)  # finish on the same version
        if epoch in self._epoch_snapshots:
            return load(self.ds, self._epoch_snapshots[epoch])
        pinned = self.info.get("pinned_snapshot_id")
        first = self._first_snapshot()
        if self.mode == "fixed":
            if first is not None:
                return first
            if pinned:
                return load(self.ds, pinned)
            snap = latest(self.ds)
            if snap is None:
                snap = publish(self.ds, reason=f"run {self.run_id}").snapshot
            if snap is None:
                raise RunError("nothing published to train on")
            return snap
        # follow_latest
        accepted = [e["snapshot_id"] for e in self.events() if e["event"] == "snapshot_accepted"]
        if self.auto_publish:
            try:
                publish(self.ds, reason=f"run {self.run_id} epoch {epoch}")
            except PublishError as e:
                if latest(self.ds) is None:
                    raise RunError(f"nothing to train on: {e}") from e
        cand = latest(self.ds)
        if cand is None:
            raise RunError("nothing published to train on")
        if first is None:
            return cand
        baseline = load(self.ds, accepted[-1]) if accepted else first
        prev = baseline if accepted else load(self.ds, self._last_epoch_snapshot() or first.id)
        changed = [k for k in ("schema_hash", "transform_hash", "normalization_hash")
                   if cand.manifest[k] != baseline.manifest[k]]
        if changed:
            warnings.warn(f"latest snapshot {cand.id} changes {changed}; staying on {prev.id} "
                          "until the researcher accepts it (run.accept_snapshot)", stacklevel=3)
            self._event("incompatible_latest", epoch=epoch, candidate=cand.id, changed=changed,
                        staying_on=prev.id)
            return prev
        return cand

    def _last_epoch_snapshot(self) -> str | None:
        begins = [e for e in self.events() if e["event"] == "epoch_begin"]
        return begins[-1]["snapshot_id"] if begins else None

    def accept_snapshot(self, snapshot_id: str, reason: str) -> None:
        """Explicitly move the run to a snapshot with a different schema or normalization."""
        if self.mode == "fixed":
            raise RunError("a fixed run keeps one snapshot; start a new run instead")
        snap = load(self.ds, snapshot_id)
        self._event("snapshot_accepted", snapshot_id=snap.id, reason=reason)

    # -- epochs --------------------------------------------------------------
    def begin_epoch(self, epoch: int) -> EpochView:
        if self._pending:
            self._drop_pending("new epoch")
        snap = self._choose(epoch)
        try:
            self._check(snap)
        except SnapshotUnavailable as e:
            self._event("read_paused", epoch=epoch, snapshot_id=snap.id, problems=e.problems)
            raise
        index = _build_index(self.ds, snap, self.split)
        order = epoch_order(index.ids, self.seed, epoch, snap.composition_hash)
        position = self._resume_position if self._resume_epoch == epoch else 0
        self._event("epoch_begin", epoch=epoch, snapshot_id=snap.id,
                    composition_hash=snap.composition_hash,
                    manifest_sha256=snap.manifest_sha256, rule_hash=snap.manifest["rule_hash"],
                    order_hash=sha256_bytes("\n".join(order).encode()), samples=len(order),
                    episodes=len({parse_sample_id(i)[0] for i in order}), position=position,
                    resumed=self._resume_epoch == epoch)
        self._epoch_snapshots[epoch] = snap.id
        self._positions = {sid: i for i, sid in enumerate(order)}
        self._confirmed_in_epoch = position
        self._view = EpochView(self, epoch, snap, index, order, position)
        self._resume_epoch = None
        self._next_epoch = epoch
        return self._view

    def report(self, ids: list[str], result: Any = None) -> None:
        """Tell the run what happened to a batch.

        ``result`` may be None (an optimizer step was taken), a dict with
        ``optimizer_step`` (False for a micro-batch whose gradients are accumulated) and/or
        ``skipped`` (True when the step was cancelled), or any object with those attributes.
        """
        if self._view is None:
            raise RunError("report() outside an epoch")
        step = _get(result, "optimizer_step", True)
        skipped = _get(result, "skipped", False)
        ids = list(ids)
        unknown = [i for i in ids if i not in self._positions]
        if unknown:
            raise RunError(f"{len(unknown)} ids are not samples of this epoch, e.g. {unknown[0]}")
        if skipped:
            # a cancelled step confirms nothing and does not move the restore position
            dropped = self._pending + ids
            self._pending = []
            self._steps += 1
            self._event("step_skipped", epoch=self._view.epoch, step=self._steps,
                        n=len(dropped), ranges=_ranges(dropped))
            return
        if not step:
            self._pending.extend(ids)
            self._event("microbatch", epoch=self._view.epoch, n=len(ids))
            return
        confirmed = self._pending + ids
        self._pending = []
        mask = self._view._reader.mask
        used = [i for i in confirmed if mask.get(i, False)]
        self._steps += 1
        self._advance(confirmed)
        self._event("used", epoch=self._view.epoch, step=self._steps, n=len(used),
                    masked=len(confirmed) - len(used), ranges=_ranges(used),
                    position=self._confirmed_in_epoch,
                    metrics=_numbers(_get(result, "metrics", None)),
                    **({"batch": _ranges(confirmed)} if len(used) < len(confirmed) else {}))

    def _advance(self, ids: list[str]) -> None:
        if ids:
            self._confirmed_in_epoch = max(self._confirmed_in_epoch,
                                           max(self._positions[i] for i in ids) + 1)

    def _drop_pending(self, why: str) -> None:
        self._event("unconfirmed_dropped", n=len(self._pending), reason=why,
                    ranges=_ranges(self._pending))
        self._pending = []

    def checkpoint(self, path: str | Path | None = None) -> dict[str, Any]:
        """Record a restore point at the current confirmed position (weights are the
        trainer's job; the file is hashed if it exists)."""
        if self._view is None:
            raise RunError("checkpoint() outside an epoch")
        entry = {"epoch": self._view.epoch, "position": self._confirmed_in_epoch,
                 "snapshot_id": self._view.snapshot_id, "step": self._steps,
                 "reads": self._reads, **_ckpt(path)}
        self._event("checkpoint", **entry)
        return entry

    def end_epoch(self, epoch: int, metrics: dict[str, Any] | None = None,
                  checkpoint: str | Path | None = None) -> None:
        if self._view is None or self._view.epoch != epoch:
            raise RunError(f"epoch {epoch} is not the open epoch")
        if self._pending:
            self._drop_pending("epoch ended before an optimizer step")
        self._event("epoch_end", epoch=epoch, snapshot_id=self._view.snapshot_id,
                    position=self._confirmed_in_epoch, samples=len(self._view.order),
                    metrics=_numbers(metrics), step=self._steps, reads=self._reads,
                    **_ckpt(checkpoint))
        self._view = None
        self._next_epoch = epoch + 1

    def eval_batches(self, batch_size: int = 32) -> Iterator[Batch]:
        """Validation samples of the run's first snapshot: fixed for the whole run."""
        first = self._first_snapshot()
        if first is None:
            raise RunError("start an epoch first")
        self._check(first)
        index = _build_index(self.ds, first, "validation")
        reader = SampleReader(self.ds.root, index.ids, index.mask, index.schema)
        for start in range(0, len(reader), batch_size):
            yield collate_numpy([reader[i] for i in range(start, min(start + batch_size,
                                                                     len(reader)))])

    # -- accounting ------------------------------------------------------------
    def usage(self) -> dict[str, Any]:
        """Confirmed use per sample id, with rolled-back events removed."""
        used: dict[str, int] = {}
        events = self.events()
        cut = _rollback_cuts(events)
        for i, e in enumerate(events):
            if e["event"] == "used" and not _rolled_back(i, cut):
                for sid in _expand(e["ranges"]):
                    used[sid] = used.get(sid, 0) + 1
        return {"samples": len(used), "uses": sum(used.values()), "by_id": used}

    # -- resume ----------------------------------------------------------------
    def _restore(self) -> None:
        events = self.events()
        for e in events:
            if e["event"] == "epoch_begin":
                self._epoch_snapshots[e["epoch"]] = e["snapshot_id"]
            if e["event"] in ("used", "step_skipped"):
                self._steps = e.get("step", self._steps + 1)
            elif e["event"] == "read":
                self._reads = e.get("number", self._reads) + 1
            elif e["event"] == "rollback":
                self._steps, self._reads = e.get("step", self._steps), e.get("reads", self._reads)
        at = max((i for i, e in enumerate(events)
                  if e["event"] in ("epoch_begin", "epoch_end", "rollback")), default=None)
        if at is None:
            return
        last = events[at]
        if last["event"] == "epoch_end":
            self._next_epoch = last["epoch"] + 1
            return
        epoch = self._next_epoch = last["epoch"]
        if last["event"] == "rollback":
            position, snap_id = last["to_position"], self._epoch_snapshots.get(epoch)
        else:
            position, snap_id = last.get("position", 0), last["snapshot_id"]
            used = [e for e in events[at:] if e["event"] == "used"]
            if used:
                position = used[-1]["position"]  # position of the last confirmed batch
        if snap_id is None:
            return  # went back to an epoch that had not started
        snap = load(self.ds, snap_id)
        self._check(snap)  # first check the hashes
        self._resume_epoch = epoch
        self._resume_snapshot = snap.id
        self._resume_position = position
        self._event("resume", epoch=epoch, snapshot_id=snap.id, position=position)

    def resume_from_checkpoint(self) -> dict[str, Any] | None:
        """The trainer restored the last saved weights: confirmations made after them no longer
        count. Restore points are ``checkpoint()`` and ``end_epoch(checkpoint=...)``. Returns
        the restore point, with the path and hash given when it was recorded; None if no
        weights were ever saved: then the run starts from its beginning."""
        events = self.events()
        at = max((i for i, e in enumerate(events) if e["event"] == "checkpoint"
                  or (e["event"] == "epoch_end" and e.get("checkpoint"))), default=None)
        if at is None:
            at = -1
            ck = {"event": "checkpoint", "epoch": min(self._epoch_snapshots, default=0),
                  "position": 0, "step": 0, "reads": 0}
        else:
            ck = events[at]
        ended = ck["event"] == "epoch_end"
        epoch, position = (ck["epoch"] + 1, 0) if ended else (ck["epoch"], ck["position"])
        self._steps, self._reads = ck.get("step", self._steps), ck.get("reads", self._reads)
        self._pending, self._view = [], None
        self._event("rollback", epoch=epoch, to_position=position, after_event=at,
                    step=self._steps, reads=self._reads)
        self._next_epoch = epoch
        self._resume_snapshot = self._epoch_snapshots.get(epoch)
        self._resume_epoch = epoch if self._resume_snapshot else None
        self._resume_position = position if self._resume_snapshot else 0
        return ck if at >= 0 else None


def _cut_torn_line(path: Path) -> None:
    """A power cut can leave half a line at the end; it was never acknowledged."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with open(path, "r+b") as f:
            f.truncate(data.rfind(b"\n") + 1)


def _numbers(metrics: Any) -> dict[str, float] | None:
    """Plain finite floats from python, numpy or torch scalars; anything else is left out."""
    if not metrics:
        return None
    out = {}
    for k, v in dict(metrics).items():
        try:
            x = float(v.item() if hasattr(v, "item") else v)  # .item(): no autograd warning
        except (TypeError, ValueError, RuntimeError):
            continue
        if math.isfinite(x):
            out[str(k)] = x
    return out or None


def _get(result: Any, name: str, default: Any) -> Any:
    if result is None:
        return default
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _ckpt(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    p = Path(path)
    out: dict[str, Any] = {"checkpoint": str(p)}
    if p.is_file():
        out["checkpoint_sha256"] = sha256_file(p)
    return out


def _ranges(ids: list[str]) -> dict[str, list[list[int]]]:
    """{episode_id: [[seq_from, seq_to_inclusive], ...]} - ids and ranges, compactly."""
    by_ep: dict[str, list[int]] = {}
    for sid in ids:
        ep, seq = parse_sample_id(sid)
        by_ep.setdefault(ep, []).append(seq)
    out = {}
    for ep, seqs in by_ep.items():
        seqs = sorted(set(seqs))
        rs = [[seqs[0], seqs[0]]]
        for s in seqs[1:]:
            if s == rs[-1][1] + 1:
                rs[-1][1] = s
            else:
                rs.append([s, s])
        out[ep] = rs
    return out


def _expand(ranges: dict[str, list[list[int]]]) -> list[str]:
    return [sample_id(ep, s) for ep, rs in ranges.items() for a, b in rs for s in range(a, b + 1)]


def _rollback_cuts(events: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Event ranges taken back by a rollback: everything between the restore point and it."""
    out = []
    for i, e in enumerate(events):
        if e["event"] == "rollback":
            at = e.get("after_event")
            if at is None:  # journals written before after_event existed
                at = max(j for j in range(i) if events[j]["event"] == "checkpoint")
            out.append((at, i))
    return out


def _rolled_back(i: int, cuts: list[tuple[int, int]]) -> bool:
    return any(a < i < b for a, b in cuts)
