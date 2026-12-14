"""Regenerate fixtures/rlds_tiny with TFDS (reference RLDS fixture).

Needs tensorflow + tensorflow-datasets. Writes fixtures/rlds_tiny/tiny_rlds/1.0.0/ with
3 episodes in the RLDS layout:
  0: reaches the goal (is_terminal on the last step)
  1: cut by a time limit (is_last without is_terminal)
  2: flagged invalid in episode_metadata

    python fixtures/make_rlds_fixture.py fixtures/rlds_tiny
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow_datasets as tfds

out = Path(sys.argv[1] if len(sys.argv) > 1 else "fixtures/rlds_tiny").resolve()


class TinyRlds(tfds.core.GeneratorBasedBuilder):
    VERSION = tfds.core.Version("1.0.0")

    def _info(self):
        return tfds.core.DatasetInfo(
            builder=self,
            description="Tiny RLDS fixture for robotdata-sdk tests.",
            features=tfds.features.FeaturesDict({
                "steps": tfds.features.Dataset({
                    "observation": tfds.features.FeaturesDict({
                        "state": tfds.features.Tensor(shape=(4,), dtype=np.float32),
                        "image": tfds.features.Image(shape=(8, 8, 3)),
                    }),
                    "action": tfds.features.Tensor(shape=(2,), dtype=np.float32),
                    "reward": tfds.features.Scalar(dtype=np.float32),
                    "discount": tfds.features.Scalar(dtype=np.float32),
                    "is_first": tfds.features.Scalar(dtype=np.bool_),
                    "is_last": tfds.features.Scalar(dtype=np.bool_),
                    "is_terminal": tfds.features.Scalar(dtype=np.bool_),
                    "language_instruction": tfds.features.Text(),
                }),
                "episode_metadata": tfds.features.FeaturesDict({
                    "file_path": tfds.features.Text(),
                    "invalid": tfds.features.Scalar(dtype=np.bool_),
                }),
            }),
        )

    def _split_generators(self, dl_manager):
        return {"train": self._generate_examples()}

    def _generate_examples(self):
        rng = np.random.default_rng(3)
        specs = [(6, True, False, "reach the red goal"),
                 (8, False, False, "reach the blue goal"),
                 (5, True, True, "reach the red goal")]
        for e, (n, terminal, invalid, text) in enumerate(specs):
            steps = []
            pos = rng.uniform(-1, 1, 2).astype(np.float32)
            goal = rng.uniform(-1, 1, 2).astype(np.float32)
            for i in range(n):
                last = i == n - 1
                act = np.zeros(2, np.float32) if last else (goal - pos).astype(np.float32) * 0.3
                steps.append({
                    "observation": {
                        "state": np.concatenate([pos, goal]).astype(np.float32),
                        "image": np.full((8, 8, 3), (e * 70 + i * 20) % 255, np.uint8),
                    },
                    "action": act,
                    "reward": np.float32(1.0 if (last and terminal) else 0.0),
                    "discount": np.float32(0.0 if (last and terminal) else 1.0),
                    "is_first": i == 0, "is_last": last, "is_terminal": last and terminal,
                    "language_instruction": text,
                })
                pos = (pos + act).astype(np.float32)
            yield f"ep{e}", {"steps": steps,
                             "episode_metadata": {"file_path": f"ep{e}.npz", "invalid": invalid}}


if out.exists():
    shutil.rmtree(out)
builder = TinyRlds(data_dir=str(out))
builder.download_and_prepare()
for p in sorted(out.rglob("*")):
    if p.is_file():
        print(f"{p.stat().st_size:8d}  {p.relative_to(out)}")
