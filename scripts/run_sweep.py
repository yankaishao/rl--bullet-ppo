#!/usr/bin/env python
"""Run simple hyperparameter grid sweeps for PPO training."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run grid sweep experiments")
    p.add_argument("--config", type=str, required=True, help="Sweep YAML file")
    p.add_argument("--workers", type=int, default=1, help="Parallel workers (default serial)")
    return p


def _to_cli_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return str(v)


def _sanitize(s: str) -> str:
    keep = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_=."
    return "".join(ch if ch in keep else "_" for ch in s)


def _run_cmd(cmd: list[str]) -> int:
    print("[CMD]", " ".join(cmd))
    return subprocess.run(cmd).returncode


def main() -> None:
    args = _build_parser().parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        sweep_cfg = yaml.safe_load(f) or {}

    base_config = sweep_cfg["base_config"]
    seeds = list(sweep_cfg.get("seeds", [0]))
    grid: dict[str, list[Any]] = sweep_cfg.get("grid", {})
    out_root = Path(sweep_cfg.get("out_root", "out"))
    exp_name = sweep_cfg.get("exp_name", f"sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}")

    keys = list(grid.keys())
    values = [grid[k] for k in keys]
    combos = list(itertools.product(*values)) if keys else [tuple()]

    exp_root = out_root / exp_name
    exp_root.mkdir(parents=True, exist_ok=True)

    plan = {
        "base_config": base_config,
        "seeds": seeds,
        "grid": grid,
        "num_trials": len(combos),
    }
    with open(exp_root / "sweep_plan.json", "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2)

    commands: list[list[str]] = []
    for idx, combo in enumerate(combos):
        hp = dict(zip(keys, combo))
        hp_tag = "__".join([_sanitize(f"{k}={v}") for k, v in hp.items()]) if hp else "default"
        trial_dir = exp_root / f"trial_{idx:03d}_{hp_tag}"

        for seed in seeds:
            run_dir = trial_dir / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)

            cmd = [
                sys.executable,
                "-m",
                "rl_bullet.train",
                "--config",
                base_config,
                "--seed",
                str(seed),
                "--out_dir",
                str(run_dir),
            ]
            for k, v in hp.items():
                cmd.extend([f"--{k}", _to_cli_val(v)])
            commands.append(cmd)

    if args.workers <= 1:
        for cmd in commands:
            code = _run_cmd(cmd)
            if code != 0:
                raise SystemExit(code)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futures = [ex.submit(_run_cmd, cmd) for cmd in commands]
            for fut in as_completed(futures):
                code = fut.result()
                if code != 0:
                    raise SystemExit(code)

    print(f"[DONE] Sweep runs completed under: {exp_root}")


if __name__ == "__main__":
    main()
