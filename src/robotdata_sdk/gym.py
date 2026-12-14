"""Gymnasium wrapper: every reset/step becomes recorded episodes (spec §07, §13).

Per transition the row holds the observation *before* the action, the action sent, the reward
and the terminated/truncated flags of that transition. When an episode ends, the final
observation is written once as a row with no action (``is_last=True``), so no fake action is
ever invented for the last state. Values returned by the environment are passed through
unchanged. v1 supports a single (non-vector) env without auto-reset.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from robotdata_sdk.schema import infer_from_gym_spaces

if TYPE_CHECKING:
    from robotdata_sdk.recorder import Recorder

try:
    import gymnasium
except ImportError as e:  # pragma: no cover
    raise ImportError("Gymnasium support needs: pip install 'robotdata-sdk[gym]'") from e


class RecordingWrapper(gymnasium.Wrapper):
    def __init__(self, env: gymnasium.Env, recorder: Recorder, task: str, mode: str,
                 policy_id: str | None = None, success_key: str | None = None,
                 split: str = "train"):
        super().__init__(env)
        if hasattr(env, "num_envs"):
            raise TypeError("vector environments are not supported in v1")
        self.recorder = recorder
        self.task = task
        self.mode = mode
        self.policy_id = policy_id
        self.success_key = success_key
        self.split = split
        if recorder.schema is None:
            name = getattr(getattr(env, "spec", None), "id", None) or type(env.unwrapped).__name__
            recorder.set_schema(infer_from_gym_spaces(name, env.observation_space,
                                                      env.action_space))
        self._obs: Any = None
        self._in_episode = False
        self.episode_ids: list[str] = []

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None):
        if self._in_episode:
            # reset before the episode ended: keep what we have, mark it interrupted
            self._finish(outcome="unknown", end_reason="interrupted")
        obs, info = self.env.reset(seed=seed, options=options)
        ep_id = self.recorder.start_episode(
            task=self.task, mode=self.mode, policy_id=self.policy_id, split=self.split,
            extra={"seed": seed} if seed is not None else None,
        )
        self.episode_ids.append(ep_id)
        self._obs = obs
        self._in_episode = True
        return obs, info

    def step(self, action: Any):
        if not self._in_episode:
            raise RuntimeError("call reset() before step(); auto-reset is not supported in v1")
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.recorder.try_log({
            "observation": self._obs,
            "action_sent": np.asarray(action),
            "action_source": "policy" if self.mode == "train_rollout" else "unknown",
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
        })
        self._obs = obs
        if terminated or truncated:
            self.recorder.try_log({"observation": obs, "is_last": True,
                                   "terminated": bool(terminated), "truncated": bool(truncated)})
            if self.success_key is not None and self.success_key in info:
                outcome = "success" if info[self.success_key] else "failure"
            else:
                outcome = "unknown"
            self._in_episode = False
            self.recorder.end_episode(outcome=outcome,
                                      end_reason="terminated" if terminated else "truncated")
        return obs, reward, terminated, truncated, info

    def _finish(self, outcome: str, end_reason: str) -> None:
        if self._obs is not None:
            self.recorder.try_log({"observation": self._obs, "is_last": True})
        self._in_episode = False
        self.recorder.end_episode(outcome=outcome, end_reason=end_reason)

    def close(self):
        if self._in_episode:
            self._finish(outcome="unknown", end_reason="closed")
        return super().close()


def wrap(recorder: Recorder, env: Any, **kwargs: Any) -> RecordingWrapper:
    return RecordingWrapper(env, recorder, **kwargs)
