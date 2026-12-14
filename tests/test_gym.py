"""Acceptance slice C02: 20 Gymnasium attempts with reset, success and truncation."""

import gymnasium as gym
import numpy as np
import pytest

from robotdata_sdk import Dataset, Recorder


class ReachEnv(gym.Env):
    """Tiny 2-D reach task: success when close to the goal, otherwise TimeLimit truncates."""

    observation_space = gym.spaces.Box(-10, 10, shape=(4,), dtype=np.float32)
    action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = self.np_random.uniform(-1, 1, 2).astype(np.float32)
        self.goal = self.np_random.uniform(-1, 1, 2).astype(np.float32)
        return self._obs(), {}

    def _obs(self):
        return np.concatenate([self.pos, self.goal]).astype(np.float32)

    def step(self, action):
        self.pos = np.clip(self.pos + 0.3 * np.asarray(action, np.float32), -10, 10)
        dist = float(np.linalg.norm(self.pos - self.goal))
        success = dist < 0.15
        return self._obs(), -dist, success, False, {"is_success": success}


def greedy(obs, noise, rng):
    a = obs[2:] - obs[:2]
    return np.clip(a + rng.normal(0, noise, 2), -1, 1).astype(np.float32)


def test_c02_twenty_attempts(tmp_path):
    rng = np.random.default_rng(0)
    log = []  # what the policy actually saw and sent, per episode
    with Recorder.local(tmp_path, source="sim-01") as rec:
        env = rec.wrap_gymnasium(gym.wrappers.TimeLimit(ReachEnv(), max_episode_steps=12),
                                 task="reach", mode="train_rollout", policy_id="greedy@1",
                                 success_key="is_success")
        for i in range(20):
            obs, _ = env.reset(seed=i)
            pairs = []
            noise = 0.05 if i % 2 == 0 else 3.0  # odd attempts flail and hit the time limit
            while True:
                a = greedy(obs, noise, rng)
                pairs.append((obs.copy(), a.copy()))
                obs, r, term, trunc, info = env.step(a)
                if term or trunc:
                    break
            log.append((pairs, obs.copy(), term, trunc))
        env.close()

    ds = Dataset.open(tmp_path)
    eps = ds.episodes()
    assert len(eps) == 20
    assert all(c.status == "ready" for c in ds.verify())
    outcomes = {"success": 0, "failure": 0}
    reasons = {"terminated": 0, "truncated": 0}
    for ep_id, (pairs, last_obs, term, trunc) in zip(env.episode_ids, log, strict=True):
        ep = ds.episode(ep_id)
        t = ep.read().to_pydict()
        n = len(pairs)
        assert len(t["seq"]) == n + 1  # n transitions + final observation once
        # actions are not shifted: row i holds the obs the action was chosen from
        np.testing.assert_array_equal(np.array(t["observation.state"][:n], np.float32),
                                      np.stack([p[0] for p in pairs]))
        np.testing.assert_array_equal(np.array(t["action_sent"][:n], np.float32),
                                      np.stack([p[1] for p in pairs]))
        # last observation recorded once, without a fake action
        np.testing.assert_array_equal(np.array(t["observation.state"][-1], np.float32), last_obs)
        assert t["action_sent"][-1] is None and t["reward"][-1] is None
        assert t["is_last"] == [False] * n + [True]
        assert t["terminated"][n - 1] == term and t["truncated"][n - 1] == trunc
        outcomes[ep.meta["outcome"]] += 1
        reasons[ep.meta["end_reason"]] += 1
    assert outcomes["success"] > 0 and outcomes["failure"] > 0
    assert reasons["terminated"] > 0 and reasons["truncated"] > 0


def test_reset_mid_episode_marks_interrupted(tmp_path):
    with Recorder.local(tmp_path, source="sim-01") as rec:
        env = rec.wrap_gymnasium(ReachEnv(), task="reach", mode="sim")
        env.reset(seed=1)
        env.step(np.zeros(2, np.float32))
        env.step(np.zeros(2, np.float32))
        env.reset(seed=2)
        env.close()
    eps = {e.episode_id: e for e in Dataset.open(tmp_path).episodes()}
    first, second = (eps[i] for i in env.episode_ids)
    assert first.meta["end_reason"] == "interrupted"
    assert first.read().num_rows == 3
    assert second.meta["end_reason"] == "closed"


def test_env_return_values_unchanged(tmp_path):
    raw, wrapped_env = ReachEnv(), ReachEnv()
    with Recorder.local(tmp_path, source="sim-01") as rec:
        wrapped = rec.wrap_gymnasium(wrapped_env, task="reach", mode="sim")
        o1, _ = raw.reset(seed=3)
        o2, _ = wrapped.reset(seed=3)
        np.testing.assert_array_equal(o1, o2)
        a = np.array([0.5, -0.5], np.float32)
        r1, r2 = raw.step(a), wrapped.step(a)
        np.testing.assert_array_equal(r1[0], r2[0])
        assert r1[1:] == r2[1:]
        wrapped.close()


def test_cartpole_discrete_schema_inferred(tmp_path):
    with Recorder.local(tmp_path, source="cartpole") as rec:
        env = rec.wrap_gymnasium(gym.make("CartPole-v1"), task="balance", mode="sim")
        env.reset(seed=0)
        for _ in range(5):
            env.step(env.action_space.sample())
        env.close()
    s = Dataset.open(tmp_path).schema_for("cartpole")
    assert s.observation["state"].shape == (4,)
    assert s.action.dtype == "int64" and s.action.shape == ()


def test_step_before_reset_fails(tmp_path):
    with Recorder.local(tmp_path, source="sim-01") as rec:
        env = rec.wrap_gymnasium(ReachEnv(), task="reach", mode="sim")
        with pytest.raises(RuntimeError, match="reset"):
            env.step(np.zeros(2, np.float32))
