from __future__ import annotations

from pathlib import Path

from rl_bullet.train import TrainConfig, run_training


def test_train_smoke_runs(tmp_path: Path) -> None:
    out_dir = tmp_path / "smoke_run"
    cfg = TrainConfig(
        env_id="Pendulum-v1",
        total_timesteps=2048,
        num_envs=2,
        num_steps=64,
        batch_size=128,
        minibatch_size=64,
        update_epochs=2,
        eval_interval=512,
        num_eval_episodes=2,
        save_interval=512,
        out_dir=str(out_dir),
        device="cpu",
        amp=False,
        async_vector_env=False,
        record_video=False,
        early_stop=False,
    )

    run_dir = run_training(cfg)
    assert (run_dir / "last.pt").exists()
    assert (run_dir / "best.pt").exists()
