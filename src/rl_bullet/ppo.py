"""PPO algorithm components (buffer, GAE, update loop)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from rl_bullet.models import ActorCritic


@dataclass
class PPOUpdateConfig:
    update_epochs: int
    minibatch_size: int
    clip_coef: float
    ent_coef: float
    vf_coef: float
    max_grad_norm: float
    clip_vloss: bool = True
    norm_adv: bool = True
    amp: bool = False


class RolloutBuffer:
    """On-policy rollout storage for vectorized environments."""

    def __init__(self, num_steps: int, num_envs: int, obs_shape: tuple[int, ...], action_shape: tuple[int, ...]) -> None:
        self.num_steps = num_steps
        self.num_envs = num_envs

        self.obs = np.zeros((num_steps, num_envs) + obs_shape, dtype=np.float32)
        self.actions = np.zeros((num_steps, num_envs) + action_shape, dtype=np.float32)
        self.logprobs = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.rewards = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.dones = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.values = np.zeros((num_steps, num_envs), dtype=np.float32)

        self.advantages = np.zeros((num_steps, num_envs), dtype=np.float32)
        self.returns = np.zeros((num_steps, num_envs), dtype=np.float32)

    def add(
        self,
        step: int,
        obs: np.ndarray,
        action: np.ndarray,
        logprob: np.ndarray,
        reward: np.ndarray,
        done: np.ndarray,
        value: np.ndarray,
    ) -> None:
        self.obs[step] = obs
        self.actions[step] = action
        self.logprobs[step] = logprob
        self.rewards[step] = reward
        self.dones[step] = done
        self.values[step] = value

    def compute_returns_and_advantages(
        self,
        next_value: np.ndarray,
        gamma: float,
        gae_lambda: float,
    ) -> None:
        self.advantages = compute_gae(
            rewards=self.rewards,
            dones=self.dones,
            values=self.values,
            next_value=next_value,
            gamma=gamma,
            gae_lambda=gae_lambda,
        )
        self.returns = self.advantages + self.values

    def iter_minibatches(self, minibatch_size: int, device: torch.device) -> Iterator[dict[str, torch.Tensor]]:
        batch_size = self.num_steps * self.num_envs

        b_obs = torch.as_tensor(self.obs.reshape((batch_size,) + self.obs.shape[2:]), device=device)
        b_actions = torch.as_tensor(self.actions.reshape((batch_size,) + self.actions.shape[2:]), device=device)
        b_logprobs = torch.as_tensor(self.logprobs.reshape(batch_size), device=device)
        b_advantages = torch.as_tensor(self.advantages.reshape(batch_size), device=device)
        b_returns = torch.as_tensor(self.returns.reshape(batch_size), device=device)
        b_values = torch.as_tensor(self.values.reshape(batch_size), device=device)

        indices = np.arange(batch_size)
        np.random.shuffle(indices)
        for start in range(0, batch_size, minibatch_size):
            mb_inds = indices[start : start + minibatch_size]
            yield {
                "obs": b_obs[mb_inds],
                "actions": b_actions[mb_inds],
                "old_logprobs": b_logprobs[mb_inds],
                "advantages": b_advantages[mb_inds],
                "returns": b_returns[mb_inds],
                "old_values": b_values[mb_inds],
            }


def compute_gae(
    rewards: np.ndarray,
    dones: np.ndarray,
    values: np.ndarray,
    next_value: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> np.ndarray:
    """Generalized Advantage Estimation for vectorized rollouts."""
    num_steps, num_envs = rewards.shape
    advantages = np.zeros((num_steps, num_envs), dtype=np.float32)
    last_gae_lam = np.zeros(num_envs, dtype=np.float32)

    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_nonterminal = 1.0 - dones[t]
            next_values = next_value
        else:
            next_nonterminal = 1.0 - dones[t]
            next_values = values[t + 1]

        delta = rewards[t] + gamma * next_values * next_nonterminal - values[t]
        last_gae_lam = delta + gamma * gae_lambda * next_nonterminal * last_gae_lam
        advantages[t] = last_gae_lam

    return advantages


def ppo_update(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    buffer: RolloutBuffer,
    cfg: PPOUpdateConfig,
    device: torch.device,
) -> dict[str, float]:
    """Run PPO optimization over rollout data."""
    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropy_losses: list[float] = []
    approx_kls: list[float] = []
    clipfracs: list[float] = []

    for _ in range(cfg.update_epochs):
        for batch in buffer.iter_minibatches(cfg.minibatch_size, device):
            advantages = batch["advantages"]
            if cfg.norm_adv:
                advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)

            with torch.amp.autocast(device_type=device.type, enabled=cfg.amp):
                _, new_logprob, entropy, new_value = model.get_action_and_value(
                    batch["obs"], action=batch["actions"]
                )
                log_ratio = new_logprob - batch["old_logprobs"]
                ratio = torch.exp(log_ratio)

                pg_loss1 = -advantages * ratio
                pg_loss2 = -advantages * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                policy_loss = torch.max(pg_loss1, pg_loss2).mean()

                if cfg.clip_vloss:
                    value_unclipped = (new_value - batch["returns"]) ** 2
                    value_clipped = batch["old_values"] + torch.clamp(
                        new_value - batch["old_values"], -cfg.clip_coef, cfg.clip_coef
                    )
                    value_clipped_loss = (value_clipped - batch["returns"]) ** 2
                    value_loss = 0.5 * torch.max(value_unclipped, value_clipped_loss).mean()
                else:
                    value_loss = 0.5 * F.mse_loss(new_value, batch["returns"])

                entropy_loss = entropy.mean()
                loss = policy_loss + cfg.vf_coef * value_loss - cfg.ent_coef * entropy_loss

            optimizer.zero_grad(set_to_none=True)
            if cfg.amp:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

            with torch.no_grad():
                approx_kl = ((ratio - 1.0) - log_ratio).mean().item()
                clipfrac = (torch.abs(ratio - 1.0) > cfg.clip_coef).float().mean().item()

            policy_losses.append(float(policy_loss.item()))
            value_losses.append(float(value_loss.item()))
            entropy_losses.append(float(entropy_loss.item()))
            approx_kls.append(float(approx_kl))
            clipfracs.append(float(clipfrac))

    return {
        "policy_loss": float(np.mean(policy_losses)) if policy_losses else 0.0,
        "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
        "entropy": float(np.mean(entropy_losses)) if entropy_losses else 0.0,
        "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
        "clipfrac": float(np.mean(clipfracs)) if clipfracs else 0.0,
    }
