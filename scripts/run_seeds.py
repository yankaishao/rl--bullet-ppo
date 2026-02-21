#!/usr/bin/env python
"""Run multiple training runs across different seeds."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run multi-seed PPO experiments")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--seeds", type=int, nargs="+", required=True)
    p.add_argument("--out_root", type=str, default="out")
    p.add_argument("--exp_name", type=str, default=None)
    p.add_argument("--workers", type=int, default=1, help="Parallel workers; default 1 (serial)")
    p.add_argument(
        "--extra_args",
        nargs=argparse.REMAINDER,
        default=[],
        help="Extra args passed to train.py after '--extra_args'",
    )
    return p


def _run_one(seed: int, config: str, run_dir: Path, extra_args: list[str]) -> int:
    cmd = [
        sys.executable,
        "-m",
        "rl_bullet.train",
        "--config",
        config,
        "--seed",
        str(seed),
        "--out_dir",
        str(run_dir),
    ] + extra_args

    print(f"[RUN] seed={seed} -> {run_dir}")
    print("[CMD]", " ".join(cmd))
    proc = subprocess.run(cmd)
    return proc.returncode


def main() -> None:
    args = _build_parser().parse_args()

    exp_name = args.exp_name or f"seeds_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    exp_root = Path(args.out_root) / exp_name
    exp_root.mkdir(parents=True, exist_ok=True)

    meta = {
        "config": args.config,
        "seeds": args.seeds,
        "exp_name": exp_name,
        "workers": args.workers,
        "extra_args": args.extra_args,
    }
    with open(exp_root / "experiment.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    if args.workers <= 1:
        for seed in args.seeds:
            run_dir = exp_root / f"seed_{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            code = _run_one(seed=seed, config=args.config, run_dir=run_dir, extra_args=args.extra_args)
            if code != 0:
                raise SystemExit(code)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        futures = []
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            for seed in args.seeds:
                run_dir = exp_root / f"seed_{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                futures.append(
                    ex.submit(_run_one, seed=seed, config=args.config, run_dir=run_dir, extra_args=args.extra_args)
                )
            for fut in as_completed(futures):
                code = fut.result()
                if code != 0:
                    raise SystemExit(code)

    print(f"[DONE] Multi-seed runs completed under: {exp_root}")


if __name__ == "__main__":
    main()
