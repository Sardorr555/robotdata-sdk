import numpy as np
import pytest

from robotdata_sdk import SourceSchema

ARM_SCHEMA = {
    "schema_version": 1,
    "name": "arm-v1",
    "observation": {
        "state": {"dtype": "float32", "shape": [6], "unit": "rad",
                  "names": ["j1", "j2", "j3", "j4", "j5", "j6"]},
        "gripper": {"dtype": "float32", "shape": [], "unit": "m"},
    },
    "action": {"dtype": "float32", "shape": [6], "unit": "rad"},
}


@pytest.fixture
def arm_schema() -> SourceSchema:
    return SourceSchema.from_dict(ARM_SCHEMA)


def fake_arm_steps(n: int, seed: int = 0, dt_ns: int = 10_000_000):
    """Deterministic fake 6-DoF arm trajectory at 100 Hz: (t_ns, step dict)."""
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, np.pi, 6)
    for i in range(n):
        t = i * dt_ns
        q = np.sin(phase + i * 0.05).astype(np.float32)
        yield t, {
            "observation": {"state": q, "gripper": np.float32(0.02 + 0.001 * (i % 5))},
            "action_sent": (q + 0.01).astype(np.float32),
            "action_pred": (q + 0.011).astype(np.float32),
            "action_source": "policy",
            "reward": 0.0,
        }
