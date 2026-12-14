"""Record 10 CartPole attempts offline, then list and verify them.

    pip install -e ".[gym]"
    python examples/record_gym.py ./runs
    robotdata scan ./runs
    robotdata verify ./runs
"""

import sys

import gymnasium as gym

from robotdata_sdk import Dataset, Recorder

root = sys.argv[1] if len(sys.argv) > 1 else "./runs"

with Recorder.local(root, source="sim-cartpole") as rec:
    env = rec.wrap_gymnasium(gym.make("CartPole-v1", max_episode_steps=200),
                             task="balance", mode="train_rollout", policy_id="random@0")
    for seed in range(10):
        obs, info = env.reset(seed=seed)
        while True:
            obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
            if terminated or truncated:
                break
    env.close()
    print(rec.status())

ds = Dataset.open(root)
for ep in ds.episodes():
    chk = ep.check()
    print(f"{ep.episode_id[:8]}  {ep.read().num_rows:4d} rows  {ep.meta['end_reason']:<10} "
          f"{chk.status}")
