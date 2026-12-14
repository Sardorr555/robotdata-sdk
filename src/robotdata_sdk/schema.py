"""Data contract v1 (spec §08).

A source schema fixes names, dtypes, shapes and units of everything a step carries.
Example (JSON)::

    {
      "schema_version": 1,
      "name": "arm-v1",
      "observation": {
        "state": {"dtype": "float32", "shape": [6], "unit": "rad",
                  "names": ["j1", "j2", "j3", "j4", "j5", "j6"]}
      },
      "action": {"dtype": "float32", "shape": [6], "unit": "rad"}
    }

Every step row then has the columns::

    seq, t_ns, observation.<name>..., action_sent, action_pred, action_source,
    intervention, reward, discount, terminated, truncated, is_last
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa

from robotdata_sdk._util import canonical_json, read_json, sha256_bytes

SCHEMA_VERSION = 1

ALLOWED_DTYPES = {
    "float16", "float32", "float64",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "bool",
}

ACTION_SOURCES = ("policy", "human", "unknown")
MODES = ("train_rollout", "demonstration", "teleop", "eval", "sim")
OUTCOMES = ("success", "failure", "cancelled", "unknown")
SPLITS = ("train", "validation", "test")


class SchemaError(ValueError):
    """Raised when a schema or a step does not satisfy the data contract."""


@dataclass(frozen=True)
class FieldSpec:
    dtype: str
    shape: tuple[int, ...]
    unit: str = "unknown"
    names: tuple[str, ...] | None = None
    frame: str | None = None

    def __post_init__(self) -> None:
        if self.dtype not in ALLOWED_DTYPES:
            raise SchemaError(f"unsupported dtype {self.dtype!r}")
        if any((not isinstance(d, int)) or d <= 0 for d in self.shape):
            raise SchemaError(f"shape must be positive ints, got {self.shape!r}")
        if self.names is not None and self.shape and len(self.names) != self.shape[-1]:
            raise SchemaError(f"{len(self.names)} names for last dimension {self.shape[-1]}")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> FieldSpec:
        return cls(
            dtype=d["dtype"],
            shape=tuple(d.get("shape", [])),
            unit=d.get("unit", "unknown"),
            names=tuple(d["names"]) if d.get("names") else None,
            frame=d.get("frame"),
        )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"dtype": self.dtype, "shape": list(self.shape), "unit": self.unit}
        if self.names:
            out["names"] = list(self.names)
        if self.frame:
            out["frame"] = self.frame
        return out

    @property
    def size(self) -> int:
        return int(np.prod(self.shape)) if self.shape else 1

    def arrow_type(self) -> pa.DataType:
        # Arrays are stored flattened (row-major) as variable-size lists: Parquet round-trips
        # of fixed-size lists with nulls differ across pyarrow versions. The schema keeps the
        # real shape, and every value is checked against it before it is written.
        base = pa.from_numpy_dtype(np.dtype(self.dtype))
        return pa.list_(base) if self.shape else base

    def coerce(self, value: Any, column: str) -> Any:
        """Validate one value and return what goes into the Arrow column."""
        arr = np.asarray(value)
        if arr.shape != self.shape:
            raise SchemaError(f"{column}: shape {arr.shape} != schema {self.shape}")
        if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
            raise SchemaError(f"{column}: NaN or Inf is not allowed")
        try:
            arr = arr.astype(self.dtype, casting="same_kind" if arr.dtype.kind == "f" else "unsafe",
                             copy=True)
        except TypeError as e:
            raise SchemaError(f"{column}: cannot cast {arr.dtype} to {self.dtype}") from e
        return arr.reshape(-1) if self.shape else arr.item()


@dataclass(frozen=True)
class SourceSchema:
    name: str
    observation: dict[str, FieldSpec]
    action: FieldSpec
    schema_version: int = SCHEMA_VERSION
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise SchemaError(f"schema_version {self.schema_version} not supported")
        if not self.observation:
            raise SchemaError("schema needs at least one observation field")

    # -- (de)serialisation -------------------------------------------------
    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> SourceSchema:
        try:
            return cls(
                name=d["name"],
                observation={k: FieldSpec.from_dict(v) for k, v in d["observation"].items()},
                action=FieldSpec.from_dict(d["action"]),
                schema_version=d.get("schema_version", SCHEMA_VERSION),
            )
        except KeyError as e:
            raise SchemaError(f"schema is missing key {e}") from e

    @classmethod
    def load(cls, path: str | Path) -> SourceSchema:
        return cls.from_dict(read_json(Path(path)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "observation": {k: v.to_dict() for k, v in sorted(self.observation.items())},
            "action": self.action.to_dict(),
        }

    @property
    def schema_hash(self) -> str:
        return sha256_bytes(canonical_json(self.to_dict()))

    # -- columns -----------------------------------------------------------
    def obs_columns(self) -> list[str]:
        return [f"observation.{k}" for k in sorted(self.observation)]

    def arrow_schema(self) -> pa.Schema:
        fields = [
            pa.field("seq", pa.int64(), nullable=False),
            pa.field("t_ns", pa.int64(), nullable=False),
        ]
        for k in sorted(self.observation):
            fields.append(pa.field(f"observation.{k}", self.observation[k].arrow_type()))
        at = self.action.arrow_type()
        fields += [
            pa.field("action_sent", at),
            pa.field("action_pred", at),
            pa.field("action_source", pa.string()),
            pa.field("intervention", pa.bool_()),
            pa.field("reward", pa.float64()),
            pa.field("discount", pa.float64()),
            pa.field("terminated", pa.bool_()),
            pa.field("truncated", pa.bool_()),
            pa.field("is_last", pa.bool_()),
        ]
        return pa.schema(fields, metadata={"robotdata.schema_hash": self.schema_hash})

    def coerce_step(self, step: dict[str, Any]) -> dict[str, Any]:
        """Validate a user step dict and return a row (without seq/t_ns)."""
        row: dict[str, Any] = {}
        obs = step.get("observation")
        if obs is None:
            raise SchemaError("step has no observation")
        if not isinstance(obs, dict):
            if len(self.observation) != 1:
                raise SchemaError("observation must be a dict when the schema has several fields")
            obs = {next(iter(self.observation)): obs}
        unknown = set(obs) - set(self.observation)
        if unknown:
            raise SchemaError(f"observation fields not in schema: {sorted(unknown)}")
        for k, spec in self.observation.items():
            if k not in obs or obs[k] is None:
                raise SchemaError(f"observation.{k} is required")
            row[f"observation.{k}"] = spec.coerce(obs[k], f"observation.{k}")
        for col in ("action_sent", "action_pred"):
            v = step.get(col)
            row[col] = None if v is None else self.action.coerce(v, col)
        src = step.get("action_source", "unknown")
        if src not in ACTION_SOURCES:
            raise SchemaError(f"action_source must be one of {ACTION_SOURCES}, got {src!r}")
        row["action_source"] = src
        row["intervention"] = bool(step.get("intervention", False))
        for col in ("reward", "discount"):
            v = step.get(col)
            if v is not None:
                v = float(v)
                if not np.isfinite(v):
                    raise SchemaError(f"{col}: NaN or Inf is not allowed")
            row[col] = v
        for col in ("terminated", "truncated", "is_last"):
            row[col] = bool(step.get(col, False))
        return row


def infer_from_gym_spaces(name: str, observation_space: Any, action_space: Any) -> SourceSchema:
    """Build a schema from Gymnasium Box/Discrete spaces (Dict spaces: v2)."""
    def spec(space: Any, what: str) -> FieldSpec:
        cls = type(space).__name__
        if cls == "Box":
            return FieldSpec(dtype=str(space.dtype), shape=tuple(int(d) for d in space.shape))
        if cls == "Discrete":
            return FieldSpec(dtype="int64", shape=(), unit="index")
        if cls == "MultiBinary":
            return FieldSpec(dtype="int8", shape=tuple(int(d) for d in np.atleast_1d(space.n)))
        raise SchemaError(f"{what} space {cls} is not supported yet; pass an explicit schema")

    return SourceSchema(
        name=name,
        observation={"state": spec(observation_space, "observation")},
        action=spec(action_space, "action"),
    )
