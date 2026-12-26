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
from dataclasses import dataclass, field, replace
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
                          "MISSING_ACTION", "BAD_CLOCK"})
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
    required_cameras: tuple[str, ...] = ()            # without them an attempt goes to review
    max_frame_age_ms: int = 50                        # older images are masked for training
    max_frame_gap_ms: int = 1000                      # a longer hole goes to review

    def to_dict(self) -> dict[str, Any]:
        video = {k: v for k, v, default in (  # left out when unused: older hashes stay valid
            ("required_cameras", list(self.required_cameras), []),
            ("max_frame_age_ms", self.max_frame_age_ms, 50),
            ("max_frame_gap_ms", self.max_frame_gap_ms, 1000)) if v != default}
        return {**video, "revision": self.revision,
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
                   accept_failures=bool(d.get("accept_failures", False)),
                   required_cameras=tuple(sorted(d.get("required_cameras") or ())),
                   max_frame_age_ms=int(d.get("max_frame_age_ms", 50)),
                   max_frame_gap_ms=int(d.get("max_frame_gap_ms", 1000)))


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
             verify_files: bool = True, file_states: dict[str, str] | None = None
             ) -> dict[str, Admission]:
    """Admission of every episode in the archive under ``rule`` for one target schema.

    ``file_states`` carries the result of an earlier check, so files are not hashed again and a
    file already known to be damaged is never opened."""
    rule = rule or ds.rule
    episodes = ds.episodes()
    revoked = revoked_ids(ds)
    groups = group_splits(episodes, pinned_splits(ds))
    out: dict[str, Admission] = {}
    for ep in episodes:
        state = (file_states or {}).get(ep.episode_id)
        if state is None:
            state = ds.check_episode(ep.episode_id).status if verify_files else ep.status
        out[ep.episode_id] = _evaluate_one(ds, ep, rule, schema_hash, revoked, groups, state)
    return out


def _evaluate_one(ds: Dataset, ep: Episode, rule: Rule, schema_hash: str | None,
                  revoked: set[str], groups: dict[str, str], file_state: str) -> Admission:
    origin = ep.meta.get("origin_id") or ep.episode_id
    facts = facts_of(ep) if file_state == "ready" else None
    return admit(ep.meta, facts, rule, episode_id=ep.episode_id, file_state=file_state,
                 schema_hash=schema_hash, group_split=groups.get(origin),
                 revoked=ep.episode_id in revoked, manual=last_decision(ds, ep.episode_id))


FACT_COLUMNS = ["t_ns", "action_sent", "action_source", "intervention"]


@dataclass(frozen=True)
class EpisodeFacts:
    """What admission needs to know about the recorded steps (computed once per episode)."""

    rows: int
    end_ns: int                 # exclusive end of the attempt
    clock_ok: bool              # time never runs backwards
    actions_ok: bool            # every step but the final observation has an action
    corrections: bool           # an operator took over from the policy
    intervals: tuple[dict[str, int], ...] = ()
    cameras: tuple[dict[str, Any], ...] = ()  # name, frames, lost, longest_gap_ms, synced

    def to_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "intervals": list(self.intervals),
                "cameras": list(self.cameras)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> EpisodeFacts:
        return cls(**{**d, "intervals": tuple(d.get("intervals", ())),
                      "cameras": tuple(d.get("cameras", ()))})


def facts_of(ep: Episode) -> EpisodeFacts:
    table = ep.read(columns=FACT_COLUMNS)
    f = episode_facts(table, ep.meta)
    return replace(f, cameras=tuple(camera_facts(ep, f.end_ns)))


def camera_facts(ep: Episode, end_ns: int) -> list[dict[str, Any]]:
    """What the frame index says about every camera; no picture is decoded."""
    out = []
    for name, v in ep.cameras.items():
        edges = np.concatenate([[0], np.clip(v.t_ns, 0, None), [end_ns]]) if len(v.t_ns) \
            else np.array([0, end_ns])
        out.append({"name": name, "frames": len(v.t_ns), "lost": v.lost, "synced": v.synced,
                    "longest_gap_ms": round(float(np.diff(edges).max()) / 1e6, 1)})
    return out


def episode_facts(table: pa.Table, meta: dict[str, Any]) -> EpisodeFacts:
    t = np.asarray(table["t_ns"].to_pylist(), dtype=np.int64)
    actions = table["action_sent"].to_pylist()
    actions_ok = bool(actions) and any(a is not None for a in actions) \
        and all(a is not None for a in actions[:-1])
    # A correction is an operator taking over from the policy; in a demonstration every
    # action is already the human's, so the whole demonstration stays the target.
    ivs = interventions(table, meta) if table.num_rows and \
        meta.get("mode") in AUTONOMOUS_MODES else []
    return EpisodeFacts(rows=table.num_rows, end_ns=int(t[-1]) + 1 if len(t) else 0,
                        clock_ok=not bool(np.any(np.diff(t) < 0)), actions_ok=actions_ok,
                        corrections=bool(ivs), intervals=tuple(i.to_dict() for i in ivs))


def admit(meta: dict[str, Any], facts: EpisodeFacts | None, rule: Rule, *, episode_id: str,
          file_state: str, schema_hash: str | None = None, group_split: str | None = None,
          revoked: bool = False, manual: dict[str, Any] | None = None) -> Admission:
    """The admission rule itself: a pure function shared by the local SDK and the server."""
    declared = meta.get("split", "train")
    split = group_split or declared
    adm = Admission(episode_id, file_state, None, split=split)
    if file_state != "ready" or facts is None:
        adm.reasons.append({"incomplete": "MISSING_PART", "recording": "NOT_CLOSED"}
                           .get(file_state, "HASH_MISMATCH"))
        return adm

    hard: list[str] = []
    soft: list[str] = []
    mode = meta.get("mode")
    if revoked:
        hard.append("REVOKED")
    imported = meta.get("admission") or {}
    if imported.get("status") == "excluded":
        hard.append(imported.get("reason", "SOURCE_INVALID"))
    if schema_hash is not None and meta.get("schema_hash") != schema_hash:
        hard.append("SCHEMA_MISMATCH")
    if declared != split:
        hard.append("SPLIT_CONFLICT")
    if mode == "eval":
        hard.append("HOLDOUT")
    if rule.allowed_sources is not None and meta.get("source_id") not in rule.allowed_sources:
        hard.append("SOURCE_NOT_ALLOWED")
    if not facts.actions_ok:
        hard.append("MISSING_ACTION")
    if not facts.clock_ok:
        hard.append("BAD_CLOCK")
    if facts.corrections:
        adm.mask_kind = "human_corrections"

    outcome = meta.get("outcome") or "unknown"
    failed = outcome in ("failure", "cancelled") and not rule.accept_failures
    if mode in AUTONOMOUS_MODES:
        policy = meta.get("policy_id") or meta.get("policy_hash")
        if mode == "train_rollout" and rule.allowed_policies is not None \
                and policy not in rule.allowed_policies:
            hard.append("POLICY_NOT_ALLOWED")
        if facts.corrections:
            if rule.corrections != "accept":
                soft.append("CORRECTION_REVIEW")
        elif outcome == "unknown":
            soft.append("OUTCOME_UNKNOWN")
        elif failed:
            soft.append("FAILED_ATTEMPT")
    elif failed:
        soft.append("FAILED_ATTEMPT")
    seen = {c["name"]: c for c in facts.cameras}
    for cam in (seen.get(n) for n in rule.required_cameras):
        if cam is None or not cam["frames"]:
            soft.append("CAMERA_MISSING")
            continue
        if not cam["synced"]:
            soft.append("CLOCK_UNSYNCED")  # nobody knows which step a frame belongs to
        if cam["longest_gap_ms"] > rule.max_frame_gap_ms:
            soft.append("FRAMES_LOST")
    soft = list(dict.fromkeys(soft))
    if meta.get("end_reason") == "segment":
        soft.append("TECHNICAL_SEGMENT")  # a 60 s cut says nothing about the task (spec §07)

    adm.reasons = hard + soft
    if hard:
        adm.decision = "excluded"
        if manual:
            adm.manual = {**manual, "ignored_because": hard}
    elif manual:
        adm.manual = manual
        if manual["decision"] == "reject":
            adm.decision = "excluded"
            adm.reasons = soft + ["MANUAL_REJECT"]
        else:
            adm.decision = "eligible"
            adm.reasons = ["MANUAL_ACCEPT"]
            adm.from_ns, adm.to_ns = manual.get("from_ns"), manual.get("to_ns")
    elif "FAILED_ATTEMPT" in soft:
        adm.decision = "excluded"
    else:
        adm.decision = "review" if soft else "eligible"
    return adm


def load_rule(root: Path) -> Rule:
    p = root / "rule.json"
    return Rule.from_dict(read_json(p)) if p.exists() else Rule()


def save_rule(root: Path, rule: Rule) -> None:
    atomic_write_json(root / "rule.json", rule.to_dict())
