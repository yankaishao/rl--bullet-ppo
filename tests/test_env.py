from __future__ import annotations

import numpy as np

from rl_bullet.envs import make_env, make_vector_env


def test_make_env_single_reset_step_shapes() -> None:
    thunk = make_env(env_id="Pendulum-v1", seed=123, idx=0)
    env = thunk()
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape

    action = env.action_space.sample()
    next_obs, reward, terminated, truncated, _ = env.step(action)
    assert next_obs.shape == env.observation_space.shape
    assert np.isscalar(reward)
    assert isinstance(terminated, (bool, np.bool_))
    assert isinstance(truncated, (bool, np.bool_))
    env.close()


def test_make_vector_env_shapes() -> None:
    num_envs = 3
    envs, _ = make_vector_env(env_id="Pendulum-v1", num_envs=num_envs, seed=42, async_vector_env=False)
    obs, _ = envs.reset(seed=42)
    assert obs.shape == (num_envs,) + envs.single_observation_space.shape

    actions = np.stack([envs.single_action_space.sample() for _ in range(num_envs)], axis=0)
    next_obs, rewards, terminated, truncated, _ = envs.step(actions)
    assert next_obs.shape == (num_envs,) + envs.single_observation_space.shape
    assert rewards.shape == (num_envs,)
    assert terminated.shape == (num_envs,)
    assert truncated.shape == (num_envs,)
    envs.close()
