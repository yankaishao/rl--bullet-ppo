from __future__ import annotations

import numpy as np

from rl_bullet.rms import RunningMeanStd, VecNormalizer


def test_running_mean_std_update() -> None:
    rms = RunningMeanStd(shape=(1,), epsilon=0.0)
    x = np.array([[1.0], [3.0]], dtype=np.float64)
    rms.update(x)

    assert np.allclose(rms.mean, np.array([2.0]), atol=1e-6)
    assert np.allclose(rms.var, np.array([1.0]), atol=1e-6)


def test_vec_normalizer_obs_and_reward() -> None:
    norm = VecNormalizer(obs_shape=(2,), num_envs=2, gamma=0.99, norm_obs=True, norm_reward=True)

    obs = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    obs_n = norm.normalize_obs(obs, update=True)
    assert obs_n.shape == obs.shape
    assert np.isfinite(obs_n).all()

    rew = np.array([1.0, -1.0], dtype=np.float32)
    done = np.array([False, True])
    rew_n = norm.normalize_reward(rew, done, update=True)
    assert rew_n.shape == rew.shape
    assert np.isfinite(rew_n).all()

    state = norm.state_dict()
    norm2 = VecNormalizer(obs_shape=(2,), num_envs=2, gamma=0.99, norm_obs=True, norm_reward=True)
    norm2.load_state_dict(state)
    assert np.allclose(norm2.obs_rms.mean, norm.obs_rms.mean)
    assert np.allclose(norm2.ret_rms.var, norm.ret_rms.var)
