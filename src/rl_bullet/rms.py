"""Running statistics and vector normalization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class RMSState:
    mean: np.ndarray
    var: np.ndarray
    count: float


class RunningMeanStd:
    """Online mean/variance estimator using parallel update formulas."""

    def __init__(self, shape: tuple[int, ...] | tuple[()] = (), epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        if x.shape == self.mean.shape:
            x = np.expand_dims(x, axis=0)
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self.update_from_moments(batch_mean, batch_var, batch_count)

    def update_from_moments(self, batch_mean: np.ndarray, batch_var: np.ndarray, batch_count: int) -> None:
        if batch_count == 0:
            return
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = m2 / tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = float(tot_count)

    def state_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.copy(),
            "var": self.var.copy(),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.mean = np.asarray(state["mean"], dtype=np.float64)
        self.var = np.asarray(state["var"], dtype=np.float64)
        self.count = float(state["count"])


class VecNormalizer:
    """VecNormalize-like helper for obs/reward normalization.

    Training: update running stats.
    Evaluation: freeze updates via `set_training(False)`.
    """

    def __init__(
        self,
        obs_shape: tuple[int, ...],
        num_envs: int,
        gamma: float = 0.99,
        epsilon: float = 1e-8,
        clip_obs: float = 10.0,
        clip_reward: float = 10.0,
        norm_obs: bool = True,
        norm_reward: bool = True,
    ) -> None:
        self.gamma = gamma
        self.epsilon = epsilon
        self.clip_obs = clip_obs
        self.clip_reward = clip_reward
        self.norm_obs = norm_obs
        self.norm_reward = norm_reward

        self.obs_rms = RunningMeanStd(shape=obs_shape) if norm_obs else None
        self.ret_rms = RunningMeanStd(shape=()) if norm_reward else None
        self.returns = np.zeros(num_envs, dtype=np.float64)
        self.training = True

    def set_training(self, training: bool) -> None:
        self.training = training

    def normalize_obs(self, obs: np.ndarray, update: bool = True) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        if not self.norm_obs or self.obs_rms is None:
            return obs
        if self.training and update:
            self.obs_rms.update(obs)
        norm = (obs - self.obs_rms.mean) / np.sqrt(self.obs_rms.var + self.epsilon)
        norm = np.clip(norm, -self.clip_obs, self.clip_obs)
        return norm.astype(np.float32)

    def unnormalize_obs(self, obs: np.ndarray) -> np.ndarray:
        obs = np.asarray(obs, dtype=np.float32)
        if not self.norm_obs or self.obs_rms is None:
            return obs
        raw = obs * np.sqrt(self.obs_rms.var + self.epsilon) + self.obs_rms.mean
        return raw.astype(np.float32)

    def normalize_reward(self, reward: np.ndarray, done: np.ndarray, update: bool = True) -> np.ndarray:
        reward = np.asarray(reward, dtype=np.float32)
        done = np.asarray(done, dtype=bool)
        if not self.norm_reward or self.ret_rms is None:
            return reward

        self.returns = self.returns * self.gamma + reward
        if self.training and update:
            self.ret_rms.update(self.returns)

        denom = np.sqrt(self.ret_rms.var + self.epsilon)
        reward_norm = np.clip(reward / denom, -self.clip_reward, self.clip_reward)
        self.returns[done] = 0.0
        return reward_norm.astype(np.float32)

    def state_dict(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "clip_obs": self.clip_obs,
            "clip_reward": self.clip_reward,
            "norm_obs": self.norm_obs,
            "norm_reward": self.norm_reward,
            "training": self.training,
            "returns": self.returns.copy(),
            "obs_rms": self.obs_rms.state_dict() if self.obs_rms is not None else None,
            "ret_rms": self.ret_rms.state_dict() if self.ret_rms is not None else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.gamma = float(state.get("gamma", self.gamma))
        self.epsilon = float(state.get("epsilon", self.epsilon))
        self.clip_obs = float(state.get("clip_obs", self.clip_obs))
        self.clip_reward = float(state.get("clip_reward", self.clip_reward))
        self.norm_obs = bool(state.get("norm_obs", self.norm_obs))
        self.norm_reward = bool(state.get("norm_reward", self.norm_reward))
        self.training = bool(state.get("training", self.training))
        self.returns = np.asarray(state.get("returns", self.returns), dtype=np.float64)

        obs_state = state.get("obs_rms")
        if obs_state is not None:
            if self.obs_rms is None:
                self.obs_rms = RunningMeanStd(shape=np.asarray(obs_state["mean"]).shape)
            self.obs_rms.load_state_dict(obs_state)

        ret_state = state.get("ret_rms")
        if ret_state is not None:
            if self.ret_rms is None:
                self.ret_rms = RunningMeanStd(shape=())
            self.ret_rms.load_state_dict(ret_state)
