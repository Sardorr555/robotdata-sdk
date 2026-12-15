"""Admission rules, operator corrections and manual decisions (spec §11).

Three things are kept apart for every attempt:
* file state   - ready / incomplete / quarantined / recording (from verification);
* outcome      - success / failure / cancelled / unknown (from the application);
* decision     - eligible / review / excluded, with reason codes (from the rule).

Rule v1 for training on demonstrations: an allowed source, the dataset's schema, a pinned
split and intact files. Autonomous attempts also need an allowed profile and a success signal
from the application; without a result they stay in review. Corrections (operator takes over
from the policy) go to review by default; only confirmed human actions inside an intervention
interval become training targets, never the surrounding context.

Manual decisions are stored next to the archive, never inside the source data, and cannot
override damage, revocation, an incompatible schema or split mixing.
"""

from __future__ import annotations

import getpass
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from robotdata_sdk._util import (
    atomic_write_json,
    canonical_json,
    read_json,
    sha256_bytes,
    utc_now_iso,
)

if TYPE_CHECKING:
    from robotdata_sdk.dataset import Dataset, Episode

AUTONOMOUS_MODES = ("train_rollout", "sim")
HUMAN_MODES = ("demonstration", "teleop")
SPLIT_PRIORITY = {"test": 0, "validation": 1, "train": 2}  # a group with a test member is test

# Reasons a manual decision can never override.
HARD_REASONS = frozenset({"REVOKED", "SCHEMA_MISMATCH", "SPLIT_CONFLICT", "HOLDOUT",
                          "SOURCE_INVALID", "SOURCE_NOT_ALLOWED", "POLICY_NOT_ALLOWED",
                          "MISSING_ACTION"})
VIEW_BEFORE_NS = 2_000_000_000
VIEW_AFTER_NS = 1_000_000_000


@dataclass(frozen=True)
class Rule:
    """Admission rule. Its hash goes into every snapshot built with it."""

    revision: str = "rule-v1"
    allowed_sources: tuple[str, ...] | None = None    # None: every source
    allowed_policies: tuple[str, ...] | None = None   # None: any declared policy
    corrections: str = "review"                       # "review" or "accept"
    accept_failures: bool = False                     # failed attempts excluded by default

    def to_dict(self) -> dict[str, Any]:
        return {"revision": self.revision,
                "allowed_sources": list(self.allowed_sources) if self.allowed_sources else None,
                "allowed_policies": list(self.allowed_policies) if self.allowed_policies else None,
                "corrections": self.corrections, "accept_failures": self.accept_failures}

    @property
    def hash(self) -> str:
        return sha256_bytes(canonical_json(self.to_dict()))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Rule:
        return cls(revision=d.get("revision", "rule-v1"),
                   allowed_sources=tuple(d["allowed_sources"]) if d.get("allowed_sources")
                   else None,
                   allowed_policies=tuple(d["allowed_policies"]) if d.get("allowed_policies")
                   else None,
                   corrections=d.get("corrections", "review"),
                   accept_failures=bool(d.get("accept_failures", False)))


@dataclass
class Interval:
    from_ns: int
    to_ns: int          # exclusive
    view_from_ns: int   # 2 s before, clipped to the attempt
    view_to_ns: int     # 1 s after, clipped to the attempt

    def to_dict(self) -> dict[str, int]:
        return dict(self.__dict__)


@dataclass
class Admission:
    episode_id: str
    file_state: str                      # ready | incomplete | quarantined | recording
    decision: str | None                 # eligible | review | excluded | None (files not ready)
    reasons: list[str] = field(default_factory=list)
    split: str = "train"
    mask_kind: str = "actions"           # actions | human_corrections
    from_ns: int | None = None
    to_ns: int | None = None
    manual: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


# --------------------------------------------------------------------------- corrections


def intervention_rows(table: pa.Table, meta: dict[str, Any]) -> np.ndarray:
    """Rows inside an intervention: flagged by the app, or (in autonomous attempts) rows where
    the operator, not the policy, produced the action. Nothing is inferred beyond that."""
    flag = np.asarray(table["intervention"].to_pylist(), dtype=bool)
    if meta.get("mode") in AUTONOMOUS_MODES:
        human = np.asarray([s == "human" for s in table["action_source"].to_pylist()])
        flag = flag | human
    return flag


def interventions(table: pa.Table, meta: dict[str, Any]) -> list[Interval]:
    """[from, to) intervals in ns plus the review window (2 s before, 1 s after)."""
    rows = intervention_rows(table, meta)
    if not rows.any():
        return []
    t = np.asarray(table["t_ns"].to_pylist(), dtype=np.int64)
    end_of_attempt = int(t[-1]) + 1
    out = []
    i, n = 0, len(rows)
    while i < n:
        if not rows[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and rows[j + 1]:
            j += 1
        start = int(t[i])
        stop = int(t[j + 1]) if j + 1 < n else end_of_attempt
        out.append(Interval(start, stop, max(0, start - VIEW_BEFORE_NS),
                            min(end_of_attempt, stop + VIEW_AFTER_NS)))
        i = j + 1
    return out


def target_mask(table: pa.Table, meta: dict[str, Any], kind: str) -> np.ndarray:
    """Which rows carry a training target. Rows without an action never do."""
    has_action = np.asarray([a is not None for a in table["action_sent"].to_pylist()])
    if kind == "actions":
        return has_action
    human = np.asarray([s == "human" for s in table["action_source"].to_pylist()])
    return has_action & human & intervention_rows(table, meta)


def mask_hash(mask: np.ndarray) -> str:
    return sha256_bytes(np.packbits(mask.astype(bool)).tobytes() + len(mask).to_bytes(8, "big"))


# --------------------------------------------------------------------------- decisions


def _decisions_dir(ds: Dataset) -> Path:
    return ds.root / "decisions"


def local_author() -> str:
    try:
        return "local:" + getpass.getuser()
    except Exception:  # noqa: BLE001 - no user database in some containers
        return "local:unknown"


def decide(ds: Dataset, episode_id: str, decision: str, reason: str, *,
           from_ns: int | None = None, to_ns: int | None = None,
           rule_revision: str | None = None, author: str | None = None) -> dict[str, Any]:
    """Record a manual accept/reject (kept apart from the source data, append-only)."""
    if decision not in ("accept", "reject"):
        raise ValueError("decision must be 'accept' or 'reject'")
    if not reason:
        raise ValueError("a manual decision needs a reason")
    ds.episode(episode_id)  # KeyError for unknown ids
    entry = {"episode_id": episode_id, "decision": decision, "reason": reason,
             "author": author or local_author(), "at_utc": utc_now_iso(),
             "rule_revision": rule_revision or ds.rule.revision,
             "from_ns": from_ns, "to_ns": to_ns}
    _append(_decisions_dir(ds) / f"{episode_id}.jsonl", entry)
    return entry


def revoke(ds: Dataset, episode_id: str, reason: str, author: str | None = None) -> None:
    """Withdraw an attempt for good: it leaves future snapshots, and runs reading a snapshot
    that contains it stop at the next epoch boundary."""
    ds.episode(episode_id)
    entry = {"episode_id": episode_id, "reason": reason, "author": author or local_author(),
             "at_utc": utc_now_iso()}
    _append(ds.root / "revoked.jsonl", entry)


def revoked_ids(ds: Dataset) -> set[str]:
    p = ds.root / "revoked.jsonl"
    if not p.exists():
        return set()
    return {json.loads(line)["episode_id"] for line in p.read_text().splitlines() if line}


def last_decision(ds: Dataset, episode_id: str) -> dict[str, Any] | None:
    p = _decisions_dir(ds) / f"{episode_id}.jsonl"
    if not p.exists():
        return None
    lines = [line for line in p.read_text().splitlines() if line]
    return json.loads(lines[-1]) if lines else None


def _append(path: Path, entry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())


# --------------------------------------------------------------------------- splits


def pinned_splits(ds: Dataset) -> dict[str, str]:
    p = ds.root / "splits.json"
    return read_json(p) if p.exists() else {}


def pin_splits(ds: Dataset, groups: dict[str, str]) -> None:
    current = pinned_splits(ds)
    changed = {k: v for k, v in groups.items() if k not in current}
    if changed:
        atomic_write_json(ds.root / "splits.json", {**current, **changed})


def group_splits(episodes: list[Episode], pinned: dict[str, str]) -> dict[str, str]:
    """Split per origin group: the pinned one, else the most protected declared one
    (a group with any test member is test). Fragments and derivatives inherit it."""
    out = dict(pinned)
    for ep in episodes:
        origin = ep.meta.get("origin_id") or ep.episode_id
        declared = ep.meta.get("split", "train")
        if origin in pinned:
            continue
        cur = out.get(origin)
        if cur is None or SPLIT_PRIORITY[declared] < SPLIT_PRIORITY[cur]:
            out[origin] = declared
    return out


# --------------------------------------------------------------------------- evaluation


def evaluate(ds: Dataset, *, rule: Rule | None = None, schema_hash: str | None = None,
             verify_files: bool = True) -> dict[str, Admission]:
    """Admission of every episode in the archive under ``rule`` for one target schema."""
    rule = rule or ds.rule
    episodes = ds.episodes()
    revoked = revoked_ids(ds)
    groups = group_splits(episodes, pinned_splits(ds))
    out: dict[str, Admission] = {}
    for ep in episodes:
        out[ep.episode_id] = _evaluate_one(ds, ep, rule, schema_hash, revoked, groups,
                                           verify_files)
    return out


def _evaluate_one(ds: Dataset, ep: Episode, rule: Rule, schema_hash: str | None,
                  revoked: set[str], groups: dict[str, str], verify_files: bool) -> Admission:
    meta = ep.meta
    origin = meta.get("origin_id") or ep.episode_id
    group_split = groups.get(origin, meta.get("split", "train"))
    file_state = ds.check_episode(ep.episode_id).status if verify_files else ep.status
    adm = Admission(ep.episode_id, file_state, None, split=group_split)
    if file_state != "ready":
        adm.reasons.append({"incomplete": "MISSING_PART", "recording": "NOT_CLOSED"}
                           .get(file_state, "HASH_MISMATCH"))
        return adm

    hard: list[str] = []
    soft: list[str] = []
    if ep.episode_id in revoked:
        hard.append("REVOKED")
    imported = meta.get("admission") or {}
    if imported.get("status") == "excluded":
        hard.append(imported.get("reason", "SOURCE_INVALID"))
    if schema_hash is not None and meta.get("schema_hash") != schema_hash:
        hard.append("SCHEMA_MISMATCH")
    if meta.get("split", "train") != group_split:
        hard.append("SPLIT_CONFLICT")
    if meta.get("mode") == "eval":
        hard.append("HOLDOUT")
    if rule.allowed_sources is not None and meta.get("source_id") not in rule.allowed_sources:
        hard.append("SOURCE_NOT_ALLOWED")

    table = ep.read(columns=["t_ns", "action_sent", "action_source", "intervention"])
    actions = table["action_sent"].to_pylist()
    if not actions or all(a is None for a in actions) or any(a is None for a in actions[:-1]):
        hard.append("MISSING_ACTION")
    # A correction is an operator taking over from the policy; in a demonstration every
    # action is already the human's, so the whole demonstration stays the target.
    corrections = (meta.get("mode") in AUTONOMOUS_MODES and table.num_rows > 0
                   and bool(intervention_rows(table, meta).any()))
    if corrections:
        adm.mask_kind = "human_corrections"

    if meta.get("mode") in AUTONOMOUS_MODES:
        policy = meta.get("policy_id") or meta.get("policy_hash")
        if meta.get("mode") == "train_rollout" and rule.allowed_policies is not None \
                and policy not in rule.allowed_policies:
            hard.append("POLICY_NOT_ALLOWED")
        outcome = meta.get("outcome", "unknown")
        if corrections:
            if rule.corrections != "accept":
                soft.append("CORRECTION_REVIEW")
        elif outcome == "unknown":
            soft.append("OUTCOME_UNKNOWN")
        elif outcome in ("failure", "cancelled") and not rule.accept_failures:
            soft.append("FAILED_ATTEMPT")
    elif meta.get("outcome") in ("failure", "cancelled") and not rule.accept_failures:
        soft.append("FAILED_ATTEMPT")

    if meta.get("end_reason") == "segment":
        soft.append("TECHNICAL_SEGMENT")  # a 60 s cut says nothing about the task (spec §07)

    manual = last_decision(ds, ep.episode_id)
    adm.reasons = hard + soft
    if hard:
        adm.decision = "excluded"
        if manual:
            adm.manual = {**manual, "ignored_because": hard}
        return adm
    if manual:
        adm.manual = manual
        if manual["decision"] == "reject":
            adm.decision = "excluded"
            adm.reasons = soft + ["MANUAL_REJECT"]
        else:
            adm.decision = "eligible"
            adm.reasons = ["MANUAL_ACCEPT"]
            adm.from_ns, adm.to_ns = manual.get("from_ns"), manual.get("to_ns")
        return adm
    if "FAILED_ATTEMPT" in soft:
        adm.decision = "excluded"
    elif soft:
        adm.decision = "review"
    else:
        adm.decision = "eligible"
    return adm


def load_rule(root: Path) -> Rule:
    p = root / "rule.json"
    return Rule.from_dict(read_json(p)) if p.exists() else Rule()


def save_rule(root: Path, rule: Rule) -> None:
    atomic_write_json(root / "rule.json", rule.to_dict())
