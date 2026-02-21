"""Evaluate trained PPO checkpoints and optionally record videos."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl_bullet.envs import make_eval_env
from rl_bullet.models import ActorCritic
from rl_bullet.rms import VecNormalizer
from rl_bullet.utils import get_device, load_checkpoint, parse_hidden_sizes, str2bool


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate PPO checkpoint")
    p.add_argument("--ckpt", type=str, required=True, help="Path to checkpoint (.pt)")
    p.add_argument("--env_id", type=str, default=None, help="Optional override env id")
    p.add_argument("--num_episodes", type=int, default=10)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--record_video", type=str, default="false")
    p.add_argument("--out_dir", type=str, default=None)
    return p


@torch.no_grad()
def evaluate(
    model: ActorCritic,
    normalizer: VecNormalizer,
    env_id: str,
    seed: int,
    num_episodes: int,
    device: torch.device,
    record_video: bool,
    video_dir: Path,
) -> tuple[list[float], dict[str, Any]]:
    prev_training = normalizer.training
    normalizer.set_training(False)

    env, env_info = make_eval_env(
        env_id=env_id,
        seed=seed,
        capture_video=record_video,
        video_dir=video_dir if record_video else None,
    )

    returns: list[float] = []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        ret = 0.0

        while not done:
            obs_norm = normalizer.normalize_obs(np.expand_dims(obs, axis=0), update=False)[0]
            obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device).unsqueeze(0)
            action_t, _, _, _ = model.get_action_and_value(obs_t, deterministic=True)
            action = action_t.squeeze(0).cpu().numpy()

            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            ret += float(reward)

        returns.append(ret)

    env.close()
    normalizer.set_training(prev_training)
    return returns, {"env_info": env_info}


def main() -> None:
    args = _build_parser().parse_args()
    ckpt_path = Path(args.ckpt)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    device = get_device(args.device)
    record_video = str2bool(args.record_video)

    ckpt = load_checkpoint(ckpt_path, map_location=device)
    cfg = ckpt.get("config", {})

    env_id = args.env_id or ckpt.get("env_info", {}).get("resolved_env_id") or cfg.get("env_id", "Pendulum-v1")
    seed = int(cfg.get("seed", 0)) + 20_000

    # Infer dims from saved normalizer stats and model config.
    normalizer_state = ckpt.get("normalizer_state", {})
    obs_shape = tuple(np.asarray(normalizer_state.get("obs_rms", {}).get("mean", np.zeros(1))).shape)
    if len(obs_shape) == 0:
        obs_shape = (1,)
    obs_dim = int(np.prod(obs_shape))

    # Infer action dim from log_std parameter in checkpoint.
    log_std = ckpt["model_state"].get("log_std")
    if log_std is None:
        raise RuntimeError("Checkpoint missing actor log_std; cannot infer action dimension")
    act_dim = int(log_std.shape[0])

    hidden_sizes = parse_hidden_sizes(cfg.get("hidden_sizes", (64, 64)))
    model = ActorCritic(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_sizes=hidden_sizes,
        activation=cfg.get("activation", "tanh"),
        layer_norm=bool(cfg.get("layer_norm", False)),
        ortho_init=bool(cfg.get("ortho_init", True)),
        log_std_init=float(cfg.get("log_std_init", -0.5)),
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    normalizer = VecNormalizer(
        obs_shape=obs_shape,
        num_envs=1,
        gamma=float(cfg.get("gamma", 0.99)),
        norm_obs=bool(cfg.get("norm_obs", True)),
        norm_reward=bool(cfg.get("norm_reward", True)),
    )
    if normalizer_state:
        normalizer.load_state_dict(normalizer_state)
    normalizer.set_training(False)

    # By default, save artifacts directly under the run directory.
    # Videos then land in: out/<run>/videos/
    default_out = ckpt_path.parent
    out_dir = Path(args.out_dir) if args.out_dir else default_out
    out_dir.mkdir(parents=True, exist_ok=True)
    video_dir = out_dir / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    returns, info = evaluate(
        model=model,
        normalizer=normalizer,
        env_id=env_id,
        seed=seed,
        num_episodes=args.num_episodes,
        device=device,
        record_video=record_video,
        video_dir=video_dir,
    )

    ret_arr = np.asarray(returns, dtype=np.float32)
    result = {
        "ckpt": str(ckpt_path),
        "env_id": env_id,
        "num_episodes": int(args.num_episodes),
        "record_video": bool(record_video),
        "return_mean": float(ret_arr.mean() if ret_arr.size else 0.0),
        "return_std": float(ret_arr.std(ddof=0) if ret_arr.size else 0.0),
        "episode_returns": [float(x) for x in returns],
        "is_fallback_env": bool(getattr(info["env_info"], "is_fallback_env", False)),
    }

    with open(out_dir / "eval_results.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    with open(out_dir / "eval_results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["episode", "return"])
        writer.writeheader()
        for i, val in enumerate(returns):
            writer.writerow({"episode": i, "return": float(val)})

    print(json.dumps(result, indent=2))
    print(f"Saved eval artifacts to: {out_dir}")


if __name__ == "__main__":
    main()
