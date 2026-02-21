#!/usr/bin/env python
"""Aggregate multi-run metrics and generate summary artifacts."""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Aggregate experiment outputs")
    p.add_argument("--root", type=str, required=True, help="Experiment root dir (contains run subdirs)")
    return p


def _infer_variant_seed(run_dir: Path) -> tuple[str, int | None]:
    seed_match = re.match(r"seed[_-](\d+)", run_dir.name)
    if seed_match:
        seed = int(seed_match.group(1))
        variant = run_dir.parent.name if run_dir.parent != run_dir else "default"
        return variant, seed
    return run_dir.name, None


def _load_eval_histories(root: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for eval_csv in root.rglob("eval.csv"):
        run_dir = eval_csv.parent
        try:
            df = pd.read_csv(eval_csv)
        except Exception:
            continue
        if df.empty:
            continue
        variant, seed = _infer_variant_seed(run_dir)
        df["run_dir"] = str(run_dir)
        df["variant"] = variant
        df["seed"] = seed
        rows.append(df)

    if not rows:
        return pd.DataFrame(columns=["step", "return_mean", "return_std", "run_dir", "variant", "seed"])
    return pd.concat(rows, ignore_index=True)


def _summarize(eval_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if eval_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    per_run_rows = []
    for run_dir, grp in eval_df.groupby("run_dir"):
        grp = grp.sort_values("step")
        variant = grp["variant"].iloc[0]
        seed = grp["seed"].iloc[0]
        final_ret = float(grp["return_mean"].iloc[-1])
        best_ret = float(grp["return_mean"].max())
        per_run_rows.append(
            {
                "run_dir": run_dir,
                "variant": variant,
                "seed": seed,
                "final_return": final_ret,
                "best_return": best_ret,
            }
        )

    per_run_df = pd.DataFrame(per_run_rows)
    summary = (
        per_run_df.groupby("variant")
        .agg(
            num_runs=("run_dir", "count"),
            final_mean=("final_return", "mean"),
            final_std=("final_return", "std"),
            best_mean=("best_return", "mean"),
            best_std=("best_return", "std"),
        )
        .reset_index()
    )
    summary = summary.fillna(0.0)
    return per_run_df, summary


def _plot_curves(eval_df: pd.DataFrame, out_path: Path) -> None:
    if eval_df.empty:
        return

    plt.figure(figsize=(9, 5))
    for variant, grp in eval_df.groupby("variant"):
        curve = grp.groupby("step")["return_mean"].agg(["mean", "std"]).reset_index().sort_values("step")
        x = curve["step"].to_numpy()
        y = curve["mean"].to_numpy()
        s = curve["std"].fillna(0.0).to_numpy()
        plt.plot(x, y, label=str(variant))
        plt.fill_between(x, y - s, y + s, alpha=0.2)

    plt.xlabel("Timesteps")
    plt.ylabel("Eval Return Mean")
    plt.title("Learning Curves (mean ± std over runs)")
    plt.legend(loc="best")
    plt.grid(alpha=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def _make_report(root: Path, summary: pd.DataFrame, per_run_df: pd.DataFrame, fig_path: Path) -> str:
    lines: list[str] = []
    lines.append("# Experiment Report")
    lines.append("")
    lines.append(f"- Root: `{root}`")
    lines.append(f"- Generated at: `{datetime.now().isoformat(timespec='seconds')}`")
    lines.append(f"- Total runs: `{len(per_run_df)}`")
    lines.append("")

    if summary.empty:
        lines.append("No eval.csv files found. Nothing to summarize.")
        return "\n".join(lines)

    lines.append("## Summary (over runs/seeds)")
    lines.append("")
    lines.append(_df_to_markdown(summary))
    lines.append("")

    lines.append("## Key Figure")
    lines.append("")
    lines.append(f"![learning_curves]({fig_path.name})")
    lines.append("")

    lines.append("## Brief Conclusion")
    lines.append("")
    best_row = summary.sort_values("best_mean", ascending=False).iloc[0]
    lines.append(
        "- Best stability/performance variant: "
        f"`{best_row['variant']}` (best_mean={best_row['best_mean']:.3f}, best_std={best_row['best_std']:.3f})."
    )
    lines.append("- Use lower variance (`final_std`) variants for robust reproducibility across seeds.")
    return "\n".join(lines)


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "(empty)"

    columns = [str(c) for c in df.columns]
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows: list[str] = []

    for _, row in df.iterrows():
        vals = []
        for col in columns:
            v = row[col]
            if isinstance(v, float):
                vals.append(f"{v:.6g}")
            else:
                vals.append(str(v))
        rows.append("| " + " | ".join(vals) + " |")

    return "\n".join([header, sep] + rows)


def main() -> None:
    args = _build_parser().parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)

    eval_df = _load_eval_histories(root)
    all_eval_path = root / "all_eval.csv"
    eval_df.to_csv(all_eval_path, index=False)

    per_run_df, summary = _summarize(eval_df)
    per_run_path = root / "per_run.csv"
    summary_path = root / "summary.csv"
    per_run_df.to_csv(per_run_path, index=False)
    summary.to_csv(summary_path, index=False)

    fig_path = root / "learning_curves.png"
    _plot_curves(eval_df, fig_path)

    report = _make_report(root=root, summary=summary, per_run_df=per_run_df, fig_path=fig_path)
    report_path = root / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")

    print(f"Saved: {all_eval_path}")
    print(f"Saved: {per_run_path}")
    print(f"Saved: {summary_path}")
    print(f"Saved: {fig_path}")
    print(f"Saved: {report_path}")


if __name__ == "__main__":
    main()
