"""Environment helpers for PyBullet/Gymnasium continuous-control tasks."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import gymnasium as gym

PREFERRED_BULLET_ENVS = [
    "HopperBulletEnv-v0",
    "HalfCheetahBulletEnv-v0",
    "Walker2DBulletEnv-v0",
]
FALLBACK_ENV_ID = "Pendulum-v1"


@dataclass
class EnvBuildInfo:
    requested_env_id: str
    resolved_env_id: str
    is_fallback_env: bool
    message: str


def _try_register_bullet_envs() -> bool:
    """Try importing pybullet-envs-gymnasium to register Bullet env IDs."""
    try:
        import pybullet_envs_gymnasium  # noqa: F401

        return True
    except Exception:
        return False


def _can_make_env(env_id: str) -> bool:
    try:
        env = gym.make(env_id)
        env.close()
        return True
    except Exception:
        return False


def list_available_bullet_envs(verify_make: bool = True) -> list[str]:
    """Return registered Bullet env IDs that are make-able in current runtime."""
    _try_register_bullet_envs()
    bullet_ids = sorted([env_id for env_id in gym.registry.keys() if "Bullet" in env_id])
    if not verify_make:
        return bullet_ids
    available: list[str] = []
    for env_id in bullet_ids:
        if _can_make_env(env_id):
            available.append(env_id)
    return available


def resolve_env_id(requested_env_id: str | None) -> EnvBuildInfo:
    """Resolve env with fallback strategy required by the project."""
    requested = requested_env_id or "auto"
    _try_register_bullet_envs()

    if requested not in {"auto", "", None}:
        if _can_make_env(requested):
            return EnvBuildInfo(
                requested_env_id=requested,
                resolved_env_id=requested,
                is_fallback_env=False,
                message=f"Using requested env: {requested}",
            )
        warnings.warn(f"Requested env '{requested}' is unavailable. Trying fallback order.")

    for env_id in PREFERRED_BULLET_ENVS:
        if _can_make_env(env_id):
            if requested in {"auto", "", None}:
                message = f"Auto-selected available Bullet env: {env_id}"
            else:
                message = f"Requested env unavailable; using Bullet fallback: {env_id}"
            return EnvBuildInfo(
                requested_env_id=requested,
                resolved_env_id=env_id,
                is_fallback_env=False,
                message=message,
            )

    return EnvBuildInfo(
        requested_env_id=requested,
        resolved_env_id=FALLBACK_ENV_ID,
        is_fallback_env=True,
        message=(
            "No Bullet env is available in this runtime. Falling back to Pendulum-v1. "
            "Install/repair pybullet + pybullet-envs-gymnasium for Bullet training."
        ),
    )


def make_env(
    env_id: str,
    seed: int,
    idx: int,
    capture_video: bool = False,
    video_dir: str | Path | None = None,
    render_mode: str | None = None,
) -> Callable[[], gym.Env]:
    """Create a thunk for a single environment instance."""

    def thunk() -> gym.Env:
        kwargs = {}
        if render_mode is not None:
            kwargs["render_mode"] = render_mode
        elif capture_video:
            kwargs["render_mode"] = "rgb_array"

        env = gym.make(env_id, **kwargs)
        env = gym.wrappers.RecordEpisodeStatistics(env)
        env = gym.wrappers.ClipAction(env)

        if capture_video:
            if video_dir is None:
                raise ValueError("video_dir must be set when capture_video=True")
            video_path = Path(video_dir)
            video_path.mkdir(parents=True, exist_ok=True)
            env = gym.wrappers.RecordVideo(
                env,
                video_folder=str(video_path),
                episode_trigger=lambda episode_idx: True,
                disable_logger=True,
            )

        env_seed = seed + idx
        env.action_space.seed(env_seed)
        try:
            env.observation_space.seed(env_seed)
        except Exception:
            pass
        env.reset(seed=env_seed)
        return env

    return thunk


def make_vector_env(
    env_id: str | None,
    num_envs: int,
    seed: int,
    async_vector_env: bool = True,
) -> tuple[gym.vector.VectorEnv, EnvBuildInfo]:
    """Build Sync/Async vectorized env with fallback resolution."""
    info = resolve_env_id(env_id)
    env_fns = [
        make_env(
            env_id=info.resolved_env_id,
            seed=seed,
            idx=i,
            capture_video=False,
            video_dir=None,
            render_mode=None,
        )
        for i in range(num_envs)
    ]
    vec_cls = gym.vector.AsyncVectorEnv if async_vector_env else gym.vector.SyncVectorEnv
    envs = vec_cls(env_fns)
    return envs, info


def make_eval_env(
    env_id: str | None,
    seed: int,
    capture_video: bool = False,
    video_dir: str | Path | None = None,
) -> tuple[gym.Env, EnvBuildInfo]:
    """Build single env for evaluation (with optional video recording)."""
    info = resolve_env_id(env_id)
    thunk = make_env(
        env_id=info.resolved_env_id,
        seed=seed,
        idx=0,
        capture_video=capture_video,
        video_dir=video_dir,
        render_mode="rgb_array" if capture_video else None,
    )
    return thunk(), info
