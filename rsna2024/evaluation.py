"""Offline evaluation: confusion matrix, accuracy, F1, per-class metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

try:
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
except ImportError:  # pragma: no cover
    confusion_matrix = None  # type: ignore


CLASS_NAMES = ("normal_mild", "moderate", "severe")


def probs_to_preds(y_prob: np.ndarray) -> np.ndarray:
    return np.argmax(y_prob, axis=1)


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    """y_true: (N,) int 0..2; y_prob: (N, 3) softmax probabilities."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    y_pred = probs_to_preds(y_prob)
    n = len(y_true)
    acc = float((y_true == y_pred).sum() / max(n, 1))
    out: dict[str, Any] = {
        "accuracy": acc,
        "n_samples": int(n),
    }
    if confusion_matrix is None:  # pragma: no cover
        return out
    labels = [0, 1, 2]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out["confusion_matrix"] = cm.tolist()
    out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
    out["macro_f1"] = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    out["weighted_f1"] = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    per_recall = []
    for j in labels:
        mask = y_true == j
        if mask.sum() == 0:
            per_recall.append(0.0)
        else:
            per_recall.append(float((y_pred[mask] == j).sum() / mask.sum()))
    out["per_class_recall"] = {CLASS_NAMES[j]: per_recall[j] for j in labels}
    return out


def format_metrics_table(m: dict[str, Any]) -> str:
    lines = [
        f"accuracy: {m.get('accuracy', 0):.4f}",
        f"balanced_accuracy: {m.get('balanced_accuracy', 0):.4f}",
        f"macro_f1: {m.get('macro_f1', 0):.4f}",
    ]
    if "confusion_matrix" in m:
        lines.append("confusion_matrix [rows=true, cols=pred]:")
        for row in m["confusion_matrix"]:
            lines.append("  " + " ".join(f"{int(x):5d}" for x in row))
    return "\n".join(lines)
