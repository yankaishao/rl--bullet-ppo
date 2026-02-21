"""Neural network models for PPO."""

from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn
from torch.distributions import Normal


def _get_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "tanh":
        return nn.Tanh()
    if name == "relu":
        return nn.ReLU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Unsupported activation: {name}")


def _orthogonal_init(module: nn.Module, gain: float = 1.0) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain)
        nn.init.constant_(module.bias, 0.0)


def _build_mlp(input_dim: int, hidden_sizes: Iterable[int], activation: str, layer_norm: bool) -> nn.Sequential:
    layers: list[nn.Module] = []
    last_dim = input_dim
    for hidden_dim in hidden_sizes:
        layers.append(nn.Linear(last_dim, hidden_dim))
        if layer_norm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(_get_activation(activation))
        last_dim = hidden_dim
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Shared-trunk actor-critic for continuous control."""

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden_sizes: tuple[int, ...] = (64, 64),
        activation: str = "tanh",
        layer_norm: bool = False,
        ortho_init: bool = True,
        log_std_init: float = -0.5,
    ) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.trunk = _build_mlp(obs_dim, hidden_sizes, activation, layer_norm)
        trunk_out_dim = hidden_sizes[-1] if len(hidden_sizes) > 0 else obs_dim

        self.actor_mean = nn.Linear(trunk_out_dim, act_dim)
        self.critic = nn.Linear(trunk_out_dim, 1)
        self.log_std = nn.Parameter(torch.ones(act_dim) * log_std_init)

        if ortho_init:
            self.trunk.apply(lambda m: _orthogonal_init(m, gain=nn.init.calculate_gain("tanh")))
            _orthogonal_init(self.actor_mean, gain=0.01)
            _orthogonal_init(self.critic, gain=1.0)

    def _forward_features(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.dim() > 2:
            obs = obs.view(obs.shape[0], -1)
        return self.trunk(obs)

    def get_dist(self, obs: torch.Tensor) -> Normal:
        feat = self._forward_features(obs)
        mean = self.actor_mean(feat)
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std)

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        feat = self._forward_features(obs)
        return self.critic(feat).squeeze(-1)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self._forward_features(obs)
        mean = self.actor_mean(feat)
        std = torch.exp(self.log_std).expand_as(mean)
        dist = Normal(mean, std)

        if action is None:
            action = mean if deterministic else dist.rsample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(feat).squeeze(-1)
        return action, log_prob, entropy, value
