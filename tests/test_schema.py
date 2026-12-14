import numpy as np
import pytest

from robotdata_sdk import SchemaError, SourceSchema
from tests.conftest import ARM_SCHEMA


def test_schema_hash_is_stable_and_order_independent():
    a = SourceSchema.from_dict(ARM_SCHEMA)
    reordered = dict(ARM_SCHEMA)
    reordered["observation"] = dict(reversed(list(ARM_SCHEMA["observation"].items())))
    b = SourceSchema.from_dict(reordered)
    assert a.schema_hash == b.schema_hash
    assert len(a.schema_hash) == 64


def test_schema_hash_changes_with_units(arm_schema):
    d = arm_schema.to_dict()
    d["action"]["unit"] = "deg"
    assert SourceSchema.from_dict(d).schema_hash != arm_schema.schema_hash


def test_rejects_nan_and_wrong_shape(arm_schema):
    good = {"observation": {"state": np.zeros(6), "gripper": 0.0}}
    arm_schema.coerce_step(good)
    with pytest.raises(SchemaError, match="NaN"):
        arm_schema.coerce_step({"observation": {"state": np.full(6, np.nan), "gripper": 0.0}})
    with pytest.raises(SchemaError, match="shape"):
        arm_schema.coerce_step({"observation": {"state": np.zeros(5), "gripper": 0.0}})
    with pytest.raises(SchemaError, match="required"):
        arm_schema.coerce_step({"observation": {"state": np.zeros(6)}})
    with pytest.raises(SchemaError, match="not in schema"):
        arm_schema.coerce_step({"observation": {"state": np.zeros(6), "gripper": 0.0, "x": 1}})
    with pytest.raises(SchemaError, match="action_source"):
        arm_schema.coerce_step({**good, "action_source": "robot"})


def test_missing_action_stays_missing(arm_schema):
    row = arm_schema.coerce_step({"observation": {"state": np.zeros(6), "gripper": 0.0}})
    assert row["action_sent"] is None and row["action_pred"] is None


def test_coerce_copies_input(arm_schema):
    q = np.zeros(6, dtype=np.float32)
    row = arm_schema.coerce_step({"observation": {"state": q, "gripper": 0.0}})
    q[0] = 5.0
    assert row["observation.state"][0] == 0.0


def test_bad_schema():
    with pytest.raises(SchemaError):
        SourceSchema.from_dict({"name": "x", "observation": {}, "action": {"dtype": "float32"}})
    with pytest.raises(SchemaError):
        SourceSchema.from_dict({"name": "x", "observation": {"s": {"dtype": "complex64"}},
                                "action": {"dtype": "float32"}})
