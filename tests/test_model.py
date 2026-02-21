from __future__ import annotations

import torch

from rl_bullet.models import ActorCritic


def test_actor_critic_shapes() -> None:
    model = ActorCritic(obs_dim=5, act_dim=2, hidden_sizes=(32, 32), activation="tanh")
    obs = torch.randn(4, 5)

    action, logprob, entropy, value = model.get_action_and_value(obs)
    assert action.shape == (4, 2)
    assert logprob.shape == (4,)
    assert entropy.shape == (4,)
    assert value.shape == (4,)

    eval_action = torch.randn(4, 2)
    _, logprob2, entropy2, value2 = model.get_action_and_value(obs, action=eval_action)
    assert logprob2.shape == (4,)
    assert entropy2.shape == (4,)
    assert value2.shape == (4,)
