# rl-bullet: PyBullet Continuous Control with Pure PyTorch PPO

This project provides a full PPO training system for continuous control tasks with engineering for stability and reproducibility:
- Pure PyTorch PPO implementation (no SB3 training backend)
- Gymnasium + PyBullet env discovery and fallback
- Vectorized envs (`AsyncVectorEnv` / `SyncVectorEnv`)
- Obs/Reward normalization with checkpoint persistence
- Checkpoint/resume, auto-eval, TensorBoard logging, early stopping
- Evaluation + MP4 recording
- Multi-seed runs, hyperparameter sweep, result aggregation and report generation
- Unit tests (`pytest`)

## Environment selection and fallback
Default priority:
1. `HopperBulletEnv-v0`
2. `HalfCheetahBulletEnv-v0`
3. `Walker2DBulletEnv-v0`
4. Fallback: `Pendulum-v1` if no Bullet env is usable

When fallback happens, training logs and `config_resolved.yaml` explicitly mark `is_fallback_env: true`.

## 1) Install
```bash
python -m venv .venv  # if `python` is unavailable, use `python3`
source .venv/bin/activate
pip install -r requirements.txt
```

## 2) List available Bullet envs
```bash
python scripts/list_envs.py
```

## 3) Train (quick config)
```bash
python -m rl_bullet.train --config configs/ppo_hopper_small.yaml --total_timesteps 20000
```

Outputs are written under `out/...` and include:
- `last.pt`, `best.pt`
- `tb/` TensorBoard logs
- `metrics.jsonl`
- `eval.csv`
- `config_resolved.yaml`

TensorBoard:
```bash
tensorboard --logdir out
```

## 4) Evaluate + record video
```bash
python -m rl_bullet.eval --ckpt out/<RUN_DIR>/best.pt --num_episodes 10 --record_video true
```

MP4 files are saved in:
- `out/<RUN_DIR>/videos/` (default in `eval.py`)

## 5) Multi-seed experiment
```bash
python scripts/run_seeds.py --config configs/ppo_hopper_small.yaml --seeds 0 1 2
```

## 6) Hyperparameter sweep
```bash
python scripts/run_sweep.py --config configs/sweep_example.yaml
```

## 7) Aggregate results + report
```bash
python scripts/aggregate_results.py --root out/<EXP_NAME>
```

Generated files:
- `summary.csv`
- `per_run.csv`
- `all_eval.csv`
- `learning_curves.png`
- `REPORT.md`

## 8) Run tests
```bash
pytest -q
```

## Project layout
```text
configs/
  ppo_hopper_small.yaml
  ppo_hopper.yaml
  sweep_example.yaml
scripts/
  list_envs.py
  run_seeds.py
  run_sweep.py
  aggregate_results.py
src/rl_bullet/
  __init__.py
  envs.py
  rms.py
  models.py
  ppo.py
  utils.py
  train.py
  eval.py
tests/
  test_env.py
  test_rms.py
  test_model.py
  test_train_smoke.py
```
