#!/usr/bin/env python3
"""
Generate all figures for reports / slides: EDA, training curves, confusion matrices, model comparison.

  PYTHONPATH=. python scripts/generate_all_figures.py \\
    --data-dir "$PWD" \\
    --experiment-dir outputs/train2d_runs/run_20260401_070003 \\
    --classic-results outputs/classic_runs/results.json

Output: outputs/figures/ (by default)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from rsna2024.config import get_data_dir
from rsna2024.dataframe import prepare_training_frame
from rsna2024.figure_reports import (
    plot_eda_severity_and_series,
    plot_experiment_subfolders,
    plot_model_comparison_bar,
    plot_model_comparison_bar_per_series,
    plot_series_aggregate_training_curves,
)

DEFAULT_OUT = "outputs/figures"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default=None, help="RSNA data root for EDA plots")
    p.add_argument("--skip-eda", action="store_true", help="Skip dataset distribution figures")
    p.add_argument("--experiment-dir", type=str, default=None, help="e.g. outputs/train2d_runs/run_xxx")
    p.add_argument("--classic-results", type=str, default=None, help="Path to classic_runs/results.json")
    p.add_argument("--out-dir", type=str, default=DEFAULT_OUT)
    return p.parse_args()


def main():
    args = parse_args()
    if args.data_dir:
        os.environ["RSNA2024_DATA_DIR"] = args.data_dir
    data_dir = get_data_dir()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # --- EDA ---
    if not args.skip_eda:
        print("EDA figures...")
        frame = prepare_training_frame(data_dir, filter_existing_files=False)
        plot_eda_severity_and_series(frame, out_root / "eda", prefix="")

    # --- train_2d_complete experiment folder ---
    if args.experiment_dir:
        exp = Path(args.experiment_dir)
        summ = exp / "summary_all.json"
        fig_exp = out_root / "experiments" / exp.name
        fig_exp.mkdir(parents=True, exist_ok=True)
        plot_experiment_subfolders(exp, fig_exp)
        plot_series_aggregate_training_curves(exp, fig_exp)
        if summ.is_file():
            with open(summ, encoding="utf-8") as f:
                runs = json.load(f)
            good = [r for r in runs if "best_val_weighted_logloss" in r]
            if good:
                plot_model_comparison_bar(
                    good,
                    fig_exp / "model_comparison_val_wlogloss.png",
                    metric_key="best_val_weighted_logloss",
                    title=f"Validation weighted log loss — {exp.name} (all series × models)",
                )
                plot_model_comparison_bar_per_series(
                    good,
                    fig_exp,
                    metric_key="best_val_weighted_logloss",
                )
        print("Experiment figures ->", fig_exp)

    # --- classic_runs/results.json ---
    if args.classic_results and Path(args.classic_results).is_file():
        with open(args.classic_results, encoding="utf-8") as f:
            payload = json.load(f)
        runs = payload.get("runs") or []
        plot_model_comparison_bar(
            runs,
            out_root / "classic_runs_model_comparison.png",
            metric_key="best_val_weighted_logloss",
            title="Classic 2D sweep — validation weighted log loss",
        )
        print("Classic comparison ->", out_root / "classic_runs_model_comparison.png")

    # --- copy figures readme from docs ---
    doc = Path(__file__).resolve().parent.parent / "docs" / "FIGURES.md"
    index = out_root / "FIGURES_README.md"
    if doc.is_file():
        index.write_text(doc.read_text(encoding="utf-8"), encoding="utf-8")
        print("Wrote", index, "(from docs/FIGURES.md)")
    print("Done. Root:", out_root.resolve())


if __name__ == "__main__":
    main()
