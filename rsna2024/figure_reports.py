"""Figures for reports and slides: EDA, training curves, confusion matrix, model comparison."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns

    sns.set_theme(style="whitegrid", context="talk", font_scale=0.85)
except Exception:  # pragma: no cover
    sns = None

CLASS_LABELS_SHORT = ["Normal/Mild", "Moderate", "Severe"]

# Same order/slug rules as train_2d_complete (series_description -> folder prefix); no torch import.
MRI_SERIES_SLUG_TITLE: tuple[tuple[str, str], ...] = (
    ("Sagittal_T1", "Sagittal T1"),
    ("Axial_T2", "Axial T2"),
    ("Sagittal_T2_STIR", "Sagittal T2/STIR"),
)


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def save_fig(path: Path, dpi: int = 150) -> None:
    path = Path(path)
    _ensure_dir(path.parent)
    plt.tight_layout()
    plt.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close()


def plot_training_history_csv(history_csv: Path | str, out_path: Path | str, title: str = "") -> None:
    """Multi-panel: train CE, val weighted log loss, learning rate, val accuracy."""
    history_csv = Path(history_csv)
    df = pd.read_csv(history_csv)
    epochs = df["epoch"].values
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))
    fig.suptitle(title or "Training curves", fontsize=14, fontweight="bold")

    ax = axes[0, 0]
    if "train_loss_ce" in df.columns:
        ax.plot(epochs, df["train_loss_ce"], "o-", color="#1f77b4", label="Train CE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.legend(loc="best")

    ax = axes[0, 1]
    col = "val_weighted_logloss" if "val_weighted_logloss" in df.columns else None
    if col:
        ax.plot(epochs, df[col], "o-", color="#d62728", label="Val weighted log loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted log loss (lower is better)")
    ax.legend(loc="best")

    ax = axes[1, 0]
    if "lr" in df.columns:
        ax.plot(epochs, df["lr"], "o-", color="#2ca02c")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning rate")
    ax.set_yscale("log")

    ax = axes[1, 1]
    if "val_accuracy" in df.columns:
        ax.plot(epochs, df["val_accuracy"], "o-", color="#9467bd", label="Val accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.02)
    ax.legend(loc="best")

    save_fig(out_path)

    # Optional: F1 / balanced accuracy curves (if columns exist)
    extras = [c for c in ("val_macro_f1", "val_balanced_accuracy", "val_weighted_f1") if c in df.columns]
    if extras:
        n = len(extras)
        fig, axes = plt.subplots(1, n, figsize=(4 * max(n, 1), 4))
        if n == 1:
            axes = [axes]
        for ax, col in zip(axes, extras):
            ax.plot(epochs, df[col], "o-", color="#17becf")
            ax.set_xlabel("Epoch")
            ax.set_ylabel(col.replace("val_", "").replace("_", " "))
            ax.set_title(col)
        fig.suptitle((title or "Validation scores") + " (F1 / balanced acc)", fontsize=12)
        p = Path(out_path)
        save_fig(p.parent / (p.stem + "_f1_metrics.png"))


def plot_confusion_matrix_json(cm_json: Path | str, out_path: Path | str, title: str = "Confusion matrix") -> None:
    """Rows = true class, columns = predicted class."""
    cm_json = Path(cm_json)
    with open(cm_json, encoding="utf-8") as f:
        data = json.load(f)
    cm = np.array(data["confusion_matrix"], dtype=float)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    if sns is not None:
        sns.heatmap(
            cm,
            annot=True,
            fmt=".0f",
            cmap="Blues",
            xticklabels=[f"Pred\n{s}" for s in CLASS_LABELS_SHORT],
            yticklabels=[f"True\n{s}" for s in CLASS_LABELS_SHORT],
            ax=ax,
        )
    else:
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(CLASS_LABELS_SHORT)
        ax.set_yticklabels(CLASS_LABELS_SHORT)
    ax.set_title(title)
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    save_fig(out_path)

    # Row-normalized (recall per true class)
    rs = cm.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1.0
    cmn = cm / rs
    fig, ax = plt.subplots(figsize=(7, 5.5))
    if sns is not None:
        sns.heatmap(
            cmn,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            vmin=0,
            vmax=1,
            xticklabels=[f"Pred\n{s}" for s in CLASS_LABELS_SHORT],
            yticklabels=[f"True\n{s}" for s in CLASS_LABELS_SHORT],
            ax=ax,
        )
    ax.set_title((title or "CM") + " (row-normalized)")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    p = Path(out_path)
    save_fig(p.parent / (p.stem + "_normalized.png"))


def plot_per_class_recall_json(val_metrics_json: Path | str, out_path: Path | str) -> None:
    val_metrics_json = Path(val_metrics_json)
    with open(val_metrics_json, encoding="utf-8") as f:
        m = json.load(f)
    pr = m.get("per_class_recall") or {}
    if not pr:
        return
    keys = ["normal_mild", "moderate", "severe"]
    labels = CLASS_LABELS_SHORT
    vals = [float(pr.get(k, 0.0)) for k in keys]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(labels))
    ax.bar(x, vals, color=["#4c72b0", "#dd8452", "#55a868"])
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("Recall (validation)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Per-class recall")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=10)
    save_fig(out_path)


def plot_eda_severity_and_series(
    merged_frame: pd.DataFrame,
    out_dir: Path | str,
    prefix: str = "",
) -> None:
    """merged_frame: output of prepare_training_frame(..., filter_existing_files=False) or True."""
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    vc = merged_frame["severity"].value_counts()
    order = ["normal_mild", "moderate", "severe"]
    vc = vc.reindex([o for o in order if o in vc.index])
    colors = ["#4c72b0", "#dd8452", "#55a868"][: len(vc)]
    vc.plot(kind="bar", ax=ax, color=colors)
    ax.set_xticklabels(["Normal/Mild", "Moderate", "Severe"][: len(vc)], rotation=0)
    ax.set_ylabel("Count (merged label rows)")
    ax.set_title("Severity distribution (training table)")
    save_fig(out_dir / f"{prefix}01_severity_distribution.png")

    if "series_description" in merged_frame.columns:
        ct = pd.crosstab(merged_frame["series_description"], merged_frame["severity"])
        for o in order:
            if o not in ct.columns:
                ct[o] = 0
        ct = ct[[c for c in order if c in ct.columns]]
        fig, ax = plt.subplots(figsize=(9, 5))
        ct.plot(kind="bar", ax=ax, color=["#4c72b0", "#dd8452", "#55a868"])
        ax.set_ylabel("Count")
        ax.set_xlabel("MRI series (series_description)")
        ax.set_title("Severity counts by MRI series")
        ax.legend(title="Severity", labels=["Normal/Mild", "Moderate", "Severe"])
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")
        save_fig(out_dir / f"{prefix}02_severity_by_series.png")

        fig, ax = plt.subplots(figsize=(8, 4))
        sc = merged_frame.groupby("series_description").size().sort_values(ascending=False)
        sc.plot(kind="bar", ax=ax, color="#7f7f7f")
        ax.set_ylabel("Number of rows")
        ax.set_title("Samples per series (merged training rows)")
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=15, ha="right")
        save_fig(out_dir / f"{prefix}03_rows_per_series.png")


def plot_model_comparison_bar(
    runs: list[dict[str, Any]],
    out_path: Path | str,
    metric_key: str = "best_val_weighted_logloss",
    title: str = "Model comparison (validation)",
) -> None:
    """runs: list of dicts with 'model' and metric_key."""
    names = [r["model"] for r in runs if metric_key in r and "error" not in r]
    vals = [float(r[metric_key]) for r in runs if metric_key in r and "error" not in r]
    if not names:
        return
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 1.2), 5))
    x = np.arange(len(names))
    ax.bar(x, vals, color="#4c72b0")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=25, ha="right")
    ax.set_ylabel("Weighted log loss (lower is better)")
    ax.set_title(title)
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, f"{v:.3f}", ha="center", fontsize=9)
    save_fig(out_path)


def plot_experiment_subfolders(experiment_root: Path | str, figures_root: Path | str) -> list[Path]:
    """For each child dir containing history.csv, emit training + CM + recall plots."""
    experiment_root = Path(experiment_root)
    figures_root = Path(figures_root)
    _ensure_dir(figures_root)
    written: list[Path] = []
    for sub in sorted(experiment_root.iterdir()):
        if not sub.is_dir():
            continue
        hist = sub / "history.csv"
        if not hist.is_file():
            continue
        name = sub.name
        out_sub = figures_root / name
        _ensure_dir(out_sub)
        plot_training_history_csv(hist, out_sub / "training_curves.png", title=name.replace("__", " / "))
        cm = sub / "confusion_matrix.json"
        if cm.is_file():
            plot_confusion_matrix_json(cm, out_sub / "confusion_matrix.png", title=f"CM — {name}")
        vm = sub / "val_metrics_final.json"
        if vm.is_file():
            plot_per_class_recall_json(vm, out_sub / "per_class_recall.png")
        written.append(out_sub)
    return written


def _series_slug_from_folder_name(folder_name: str) -> str | None:
    """e.g. 'Sagittal_T1__resnet18' -> 'Sagittal_T1'."""
    if "__" not in folder_name:
        return None
    return folder_name.split("__", 1)[0]


def plot_series_overlay_history_metrics(
    experiment_root: Path | str,
    figures_root: Path | str,
    metric_key: str,
    y_label: str,
    file_prefix: str,
    title_suffix: str,
) -> list[Path]:
    """
    One figure per MRI series: overlay one curve per model (from each subfolder's history.csv).
    """
    experiment_root = Path(experiment_root)
    figures_root = Path(figures_root)
    _ensure_dir(figures_root)
    slug_to_title = {slug: title for slug, title in MRI_SERIES_SLUG_TITLE}
    written: list[Path] = []
    # group subdirs by series slug
    by_slug: dict[str, list[Path]] = defaultdict(list)
    for sub in experiment_root.iterdir():
        if not sub.is_dir():
            continue
        if not (sub / "history.csv").is_file():
            continue
        slug = _series_slug_from_folder_name(sub.name)
        if slug and slug in slug_to_title:
            by_slug[slug].append(sub)

    cmap = plt.cm.tab10
    for slug, title in slug_to_title.items():
        dirs = sorted(by_slug.get(slug, []), key=lambda p: p.name)
        if not dirs:
            continue
        fig, ax = plt.subplots(figsize=(11, 6.5))
        for i, d in enumerate(dirs):
            df = pd.read_csv(d / "history.csv")
            if metric_key not in df.columns:
                continue
            model = d.name.split("__", 1)[1]
            color = cmap(i % 10)
            ax.plot(
                df["epoch"],
                df[metric_key],
                "o-",
                label=model,
                color=color,
                linewidth=1.6,
                markersize=4,
            )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(y_label)
        ax.set_title(f"{title} — {title_suffix}")
        ax.legend(loc="best", fontsize=8, ncol=2)
        ax.grid(True, alpha=0.35)
        out = figures_root / f"{file_prefix}_{slug}.png"
        save_fig(out)
        written.append(out)
    return written


def plot_series_aggregate_training_curves(experiment_root: Path | str, figures_root: Path | str) -> dict[str, list[Path]]:
    """
    Report-friendly overlays per MRI series:
    - val weighted log loss (primary)
    - train CE
    - val macro F1 (if column present in all histories)
    """
    experiment_root = Path(experiment_root)
    figures_root = Path(figures_root)
    out: dict[str, list[Path]] = {}
    out["val_weighted_logloss"] = plot_series_overlay_history_metrics(
        experiment_root,
        figures_root,
        metric_key="val_weighted_logloss",
        y_label="Val weighted log loss (lower is better)",
        file_prefix="aggregate_val_weighted_logloss",
        title_suffix="all models — validation weighted log loss vs epoch",
    )
    out["train_loss_ce"] = plot_series_overlay_history_metrics(
        experiment_root,
        figures_root,
        metric_key="train_loss_ce",
        y_label="Train cross-entropy",
        file_prefix="aggregate_train_loss_ce",
        title_suffix="all models — train CE vs epoch",
    )
    # macro F1: only emit if histories include the column
    hists = list(experiment_root.glob("*/history.csv"))
    if hists:
        df0 = pd.read_csv(hists[0])
        if "val_macro_f1" in df0.columns:
            out["val_macro_f1"] = plot_series_overlay_history_metrics(
                experiment_root,
                figures_root,
                metric_key="val_macro_f1",
                y_label="Val macro F1",
                file_prefix="aggregate_val_macro_f1",
                title_suffix="all models — validation macro F1 vs epoch",
            )
    return out


def plot_model_comparison_bar_per_series(
    runs: list[dict[str, Any]],
    out_dir: Path | str,
    metric_key: str = "best_val_weighted_logloss",
) -> list[Path]:
    """One bar chart per series (8 models), instead of one crowded chart for all 24 runs."""
    out_dir = Path(out_dir)
    _ensure_dir(out_dir)
    by_series: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in runs:
        if metric_key not in r or "error" in r:
            continue
        ser = str(r.get("series", ""))
        by_series[ser].append(r)
    written: list[Path] = []
    for ser in sorted(by_series.keys()):
        items = sorted(by_series[ser], key=lambda x: str(x.get("model", "")))
        slug = ser.replace("/", "_").replace(" ", "_")
        plot_model_comparison_bar(
            items,
            out_dir / f"model_comparison_val_wlogloss_{slug}.png",
            metric_key=metric_key,
            title=f"{ser} — validation weighted log loss (best per run)",
        )
        written.append(out_dir / f"model_comparison_val_wlogloss_{slug}.png")
    return written
