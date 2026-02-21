"""Train PPO on Bullet/Gymnasium continuous-control tasks."""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import trange

from rl_bullet.envs import EnvBuildInfo, make_eval_env, make_vector_env
from rl_bullet.models import ActorCritic
from rl_bullet.ppo import PPOUpdateConfig, RolloutBuffer, ppo_update
from rl_bullet.rms import VecNormalizer
from rl_bullet.utils import (
    JsonlLogger,
    append_csv_row,
    ensure_dir,
    get_device,
    get_rng_state,
    load_checkpoint,
    load_yaml,
    parse_hidden_sizes,
    save_checkpoint,
    save_yaml,
    set_global_seeds,
    set_rng_state,
    str2bool,
    timestamp,
)


@dataclass
class TrainConfig:
    env_id: str = "HopperBulletEnv-v0"
    total_timesteps: int = 200_000
    num_envs: int = 4
    num_steps: int = 256
    batch_size: int = 1024
    minibatch_size: int = 256
    update_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    seed: int = 0
    device: str = "auto"
    amp: bool = False
    norm_obs: bool = True
    norm_reward: bool = True
    eval_interval: int = 10_000
    num_eval_episodes: int = 5
    record_video: bool = False
    early_stop: bool = False
    early_stop_threshold: float = 2_500.0
    early_stop_patience: int = 3
    save_interval: int = 10_000
    out_dir: str = "out/ppo_run"
    resume: str = ""
    async_vector_env: bool = True
    hidden_sizes: tuple[int, ...] = (64, 64)
    activation: str = "tanh"
    layer_norm: bool = False
    ortho_init: bool = True
    log_std_init: float = -0.5
    clip_vloss: bool = True
    norm_adv: bool = True


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train PPO for Bullet continuous-control tasks")
    p.add_argument("--config", type=str, required=False, help="Path to YAML config")

    p.add_argument("--env_id", type=str)
    p.add_argument("--total_timesteps", type=int)
    p.add_argument("--num_envs", type=int)
    p.add_argument("--num_steps", type=int)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--minibatch_size", type=int)
    p.add_argument("--update_epochs", type=int)
    p.add_argument("--gamma", type=float)
    p.add_argument("--gae_lambda", type=float)
    p.add_argument("--clip_coef", type=float)
    p.add_argument("--ent_coef", type=float)
    p.add_argument("--vf_coef", type=float)
    p.add_argument("--max_grad_norm", type=float)
    p.add_argument("--learning_rate", type=float)
    p.add_argument("--anneal_lr", type=str)
    p.add_argument("--seed", type=int)
    p.add_argument("--device", type=str)
    p.add_argument("--amp", type=str)
    p.add_argument("--norm_obs", type=str)
    p.add_argument("--norm_reward", type=str)
    p.add_argument("--eval_interval", type=int)
    p.add_argument("--num_eval_episodes", type=int)
    p.add_argument("--record_video", type=str)
    p.add_argument("--early_stop", type=str)
    p.add_argument("--early_stop_threshold", type=float)
    p.add_argument("--early_stop_patience", type=int)
    p.add_argument("--save_interval", type=int)
    p.add_argument("--out_dir", type=str)
    p.add_argument("--resume", type=str)
    p.add_argument("--async_vector_env", type=str)
    p.add_argument("--hidden_sizes", type=str, help="Comma-separated hidden sizes, e.g., 64,64")
    p.add_argument("--activation", type=str)
    p.add_argument("--layer_norm", type=str)
    p.add_argument("--ortho_init", type=str)
    p.add_argument("--log_std_init", type=float)
    p.add_argument("--clip_vloss", type=str)
    p.add_argument("--norm_adv", type=str)
    return p


def _merge_config(args: argparse.Namespace) -> TrainConfig:
    cfg_dict = asdict(TrainConfig())

    if args.config:
        yaml_cfg = load_yaml(args.config)
        cfg_dict.update(yaml_cfg)

    for key in list(cfg_dict.keys()):
        if hasattr(args, key):
            val = getattr(args, key)
            if val is not None:
                cfg_dict[key] = val

    bool_keys = {
        "anneal_lr",
        "amp",
        "norm_obs",
        "norm_reward",
        "record_video",
        "early_stop",
        "async_vector_env",
        "layer_norm",
        "ortho_init",
        "clip_vloss",
        "norm_adv",
    }
    for k in bool_keys:
        if k in cfg_dict:
            cfg_dict[k] = str2bool(cfg_dict[k])

    if "hidden_sizes" in cfg_dict:
        cfg_dict["hidden_sizes"] = parse_hidden_sizes(cfg_dict["hidden_sizes"])

    return TrainConfig(**cfg_dict)


def _extract_episode_stats(infos: dict[str, Any]) -> list[tuple[float, float]]:
    stats: list[tuple[float, float]] = []
    if not isinstance(infos, dict):
        return stats

    if "final_info" in infos and infos["final_info"] is not None:
        for item in infos["final_info"]:
            if item is None:
                continue
            ep = item.get("episode")
            if ep is None:
                continue
            ret = float(np.asarray(ep["r"]).item())
            length = float(np.asarray(ep["l"]).item())
            stats.append((ret, length))
    return stats


@torch.no_grad()
def evaluate_policy(
    model: ActorCritic,
    normalizer: VecNormalizer,
    env_id: str,
    seed: int,
    num_episodes: int,
    device: torch.device,
    capture_video: bool,
    video_dir: Path,
) -> dict[str, Any]:
    prev_training = normalizer.training
    normalizer.set_training(False)

    env, env_info = make_eval_env(
        env_id=env_id,
        seed=seed,
        capture_video=capture_video,
        video_dir=video_dir if capture_video else None,
    )

    episode_returns: list[float] = []
    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        done = False
        total_return = 0.0
        while not done:
            obs_norm = normalizer.normalize_obs(np.expand_dims(obs, axis=0), update=False)[0]
            obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device).unsqueeze(0)
            action_t, _, _, _ = model.get_action_and_value(obs_t, deterministic=True)
            action = action_t.squeeze(0).cpu().numpy()

            obs, reward, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            total_return += float(reward)
        episode_returns.append(total_return)

    env.close()
    normalizer.set_training(prev_training)

    arr = np.asarray(episode_returns, dtype=np.float32)
    return {
        "env_info": env_info,
        "returns": episode_returns,
        "return_mean": float(arr.mean() if arr.size else 0.0),
        "return_std": float(arr.std(ddof=0) if arr.size else 0.0),
    }


def _build_run_dir(cfg: TrainConfig) -> Path:
    if cfg.resume:
        return Path(cfg.resume).resolve().parent

    run_dir = Path(cfg.out_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        run_dir = Path(f"{cfg.out_dir}_{timestamp()}")
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def _ckpt_payload(
    model: ActorCritic,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: TrainConfig,
    global_step: int,
    update_idx: int,
    best_eval: float,
    normalizer: VecNormalizer,
    env_info: EnvBuildInfo,
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "config": asdict(cfg),
        "global_step": global_step,
        "update_idx": update_idx,
        "best_eval": best_eval,
        "rng_state": get_rng_state(),
        "normalizer_state": normalizer.state_dict(),
        "env_info": asdict(env_info),
    }


def run_training(cfg: TrainConfig) -> Path:
    device = get_device(cfg.device)
    amp_enabled = bool(cfg.amp and device.type == "cuda")

    set_global_seeds(cfg.seed)
    run_dir = _build_run_dir(cfg)
    tb_dir = ensure_dir(run_dir / "tb")
    video_dir = ensure_dir(run_dir / "videos")

    writer = SummaryWriter(log_dir=str(tb_dir))
    jsonl = JsonlLogger(run_dir / "metrics.jsonl")

    envs, env_info = make_vector_env(
        env_id=cfg.env_id,
        num_envs=cfg.num_envs,
        seed=cfg.seed,
        async_vector_env=cfg.async_vector_env,
    )

    if env_info.is_fallback_env:
        print(f"[ENV] {env_info.message}")
    else:
        print(f"[ENV] {env_info.resolved_env_id}")

    obs_shape = envs.single_observation_space.shape
    act_shape = envs.single_action_space.shape
    if obs_shape is None or act_shape is None:
        raise RuntimeError("Only Box observation/action spaces are supported.")

    obs_dim = int(np.prod(obs_shape))
    act_dim = int(np.prod(act_shape))

    model = ActorCritic(
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_sizes=cfg.hidden_sizes,
        activation=cfg.activation,
        layer_norm=cfg.layer_norm,
        ortho_init=cfg.ortho_init,
        log_std_init=cfg.log_std_init,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)
    scaler = torch.amp.GradScaler(device="cuda", enabled=amp_enabled)

    normalizer = VecNormalizer(
        obs_shape=obs_shape,
        num_envs=cfg.num_envs,
        gamma=cfg.gamma,
        norm_obs=cfg.norm_obs,
        norm_reward=cfg.norm_reward,
    )

    global_step = 0
    start_update = 0
    best_eval = -math.inf
    early_stop_hits = 0

    if cfg.resume:
        ckpt = load_checkpoint(cfg.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scaler_state = ckpt.get("scaler_state")
        if scaler_state:
            scaler.load_state_dict(scaler_state)
        global_step = int(ckpt.get("global_step", 0))
        start_update = int(ckpt.get("update_idx", 0))
        best_eval = float(ckpt.get("best_eval", -math.inf))
        if "normalizer_state" in ckpt:
            normalizer.load_state_dict(ckpt["normalizer_state"])
        if "rng_state" in ckpt:
            set_rng_state(ckpt["rng_state"])
        print(f"[RESUME] Loaded checkpoint from {cfg.resume} at step {global_step}")

    resolved_cfg = asdict(cfg)
    resolved_cfg["resolved_env_id"] = env_info.resolved_env_id
    resolved_cfg["is_fallback_env"] = env_info.is_fallback_env
    save_yaml(run_dir / "config_resolved.yaml", resolved_cfg)

    obs, _ = envs.reset(seed=cfg.seed)
    next_obs = normalizer.normalize_obs(obs, update=True)

    batch_size = cfg.num_envs * cfg.num_steps
    if cfg.batch_size != batch_size:
        print(
            f"[WARN] batch_size={cfg.batch_size} != num_envs*num_steps={batch_size}; "
            f"using rollout batch size {batch_size}."
        )

    updates_total = max(1, math.ceil(max(cfg.total_timesteps - global_step, 0) / batch_size))
    pbar = trange(start_update, start_update + updates_total, desc="Training", dynamic_ncols=True)

    last_eval_step = global_step
    last_save_step = global_step

    for update_idx in pbar:
        if global_step >= cfg.total_timesteps:
            break

        if cfg.anneal_lr:
            frac = 1.0 - (global_step / float(max(cfg.total_timesteps, 1)))
            lr_now = frac * cfg.learning_rate
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr_now
        else:
            lr_now = cfg.learning_rate

        buffer = RolloutBuffer(cfg.num_steps, cfg.num_envs, obs_shape=obs_shape, action_shape=act_shape)

        for step in range(cfg.num_steps):
            obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                action_t, logprob_t, _, value_t = model.get_action_and_value(obs_t)

            action = action_t.cpu().numpy()
            logprob = logprob_t.cpu().numpy()
            value = value_t.cpu().numpy()

            next_obs_raw, reward_raw, terminated, truncated, infos = envs.step(action)
            done = np.logical_or(terminated, truncated)
            reward = normalizer.normalize_reward(reward_raw, done, update=True)

            buffer.add(
                step=step,
                obs=next_obs,
                action=action,
                logprob=logprob,
                reward=reward,
                done=done.astype(np.float32),
                value=value,
            )

            next_obs = normalizer.normalize_obs(next_obs_raw, update=True)
            global_step += cfg.num_envs

            ep_stats = _extract_episode_stats(infos)
            for ep_ret, ep_len in ep_stats:
                writer.add_scalar("train/episode_return", ep_ret, global_step)
                writer.add_scalar("train/episode_length", ep_len, global_step)
                jsonl.log(
                    {
                        "type": "train_episode",
                        "step": global_step,
                        "episode_return": ep_ret,
                        "episode_length": ep_len,
                    }
                )

            if global_step >= cfg.total_timesteps:
                break

        with torch.no_grad():
            next_value = model.get_value(torch.as_tensor(next_obs, dtype=torch.float32, device=device)).cpu().numpy()
        buffer.compute_returns_and_advantages(next_value=next_value, gamma=cfg.gamma, gae_lambda=cfg.gae_lambda)

        update_cfg = PPOUpdateConfig(
            update_epochs=cfg.update_epochs,
            minibatch_size=cfg.minibatch_size,
            clip_coef=cfg.clip_coef,
            ent_coef=cfg.ent_coef,
            vf_coef=cfg.vf_coef,
            max_grad_norm=cfg.max_grad_norm,
            clip_vloss=cfg.clip_vloss,
            norm_adv=cfg.norm_adv,
            amp=amp_enabled,
        )
        losses = ppo_update(model=model, optimizer=optimizer, scaler=scaler, buffer=buffer, cfg=update_cfg, device=device)

        writer.add_scalar("loss/policy", losses["policy_loss"], global_step)
        writer.add_scalar("loss/value", losses["value_loss"], global_step)
        writer.add_scalar("loss/entropy", losses["entropy"], global_step)
        writer.add_scalar("loss/approx_kl", losses["approx_kl"], global_step)
        writer.add_scalar("loss/clipfrac", losses["clipfrac"], global_step)
        writer.add_scalar("charts/learning_rate", lr_now, global_step)

        jsonl.log(
            {
                "type": "update",
                "step": global_step,
                "learning_rate": lr_now,
                **losses,
            }
        )

        pbar.set_postfix(
            step=global_step,
            ploss=f"{losses['policy_loss']:.4f}",
            vloss=f"{losses['value_loss']:.4f}",
            eval=f"{best_eval:.2f}" if best_eval > -math.inf else "-",
        )

        should_eval = cfg.eval_interval > 0 and (global_step - last_eval_step >= cfg.eval_interval)
        should_save = cfg.save_interval > 0 and (global_step - last_save_step >= cfg.save_interval)
        final_step = global_step >= cfg.total_timesteps

        if should_eval or final_step:
            eval_metrics = evaluate_policy(
                model=model,
                normalizer=normalizer,
                env_id=env_info.resolved_env_id,
                seed=cfg.seed + 10_000,
                num_episodes=cfg.num_eval_episodes,
                device=device,
                capture_video=cfg.record_video,
                video_dir=video_dir,
            )
            eval_mean = float(eval_metrics["return_mean"])
            eval_std = float(eval_metrics["return_std"])
            writer.add_scalar("eval/return_mean", eval_mean, global_step)
            writer.add_scalar("eval/return_std", eval_std, global_step)

            jsonl.log(
                {
                    "type": "eval",
                    "step": global_step,
                    "return_mean": eval_mean,
                    "return_std": eval_std,
                    "num_episodes": cfg.num_eval_episodes,
                }
            )
            append_csv_row(
                run_dir / "eval.csv",
                ["step", "return_mean", "return_std", "num_episodes"],
                {
                    "step": global_step,
                    "return_mean": eval_mean,
                    "return_std": eval_std,
                    "num_episodes": cfg.num_eval_episodes,
                },
            )

            print(f"[EVAL] step={global_step} mean={eval_mean:.3f} std={eval_std:.3f}")
            last_eval_step = global_step

            if eval_mean > best_eval:
                best_eval = eval_mean
                payload = _ckpt_payload(
                    model=model,
                    optimizer=optimizer,
                    scaler=scaler,
                    cfg=cfg,
                    global_step=global_step,
                    update_idx=update_idx,
                    best_eval=best_eval,
                    normalizer=normalizer,
                    env_info=env_info,
                )
                save_checkpoint(run_dir / "best.pt", payload)

            if cfg.early_stop:
                if eval_mean >= cfg.early_stop_threshold:
                    early_stop_hits += 1
                else:
                    early_stop_hits = 0

        if should_save or final_step:
            payload = _ckpt_payload(
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                cfg=cfg,
                global_step=global_step,
                update_idx=update_idx,
                best_eval=best_eval,
                normalizer=normalizer,
                env_info=env_info,
            )
            save_checkpoint(run_dir / "last.pt", payload)
            last_save_step = global_step

        if cfg.early_stop and early_stop_hits >= cfg.early_stop_patience:
            print(
                f"[EARLY_STOP] eval return >= {cfg.early_stop_threshold} for "
                f"{cfg.early_stop_patience} consecutive evals."
            )
            break

    envs.close()
    jsonl.close()
    writer.close()
    print(f"[DONE] Outputs written to: {run_dir}")
    return run_dir


def main() -> None:
    parser = _build_arg_parser()
    args = parser.parse_args()
    cfg = _merge_config(args)
    run_training(cfg)


if __name__ == "__main__":
    main()
