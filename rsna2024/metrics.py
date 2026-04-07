"""Competition-aligned class weights and weighted multiclass log loss (validation)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# Official sample weights: normal/mild=1, moderate=2, severe=4
CLASS_WEIGHTS = torch.tensor([1.0, 2.0, 4.0])


def class_weights_tensor(device: torch.device | None = None) -> torch.Tensor:
    w = CLASS_WEIGHTS.clone()
    if device is not None:
        w = w.to(device)
    return w


def weighted_cross_entropy_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """targets: class index 0,1,2. weight: shape (3,) per class."""
    if weight is None:
        weight = class_weights_tensor(logits.device)
    return F.cross_entropy(logits, targets, weight=weight)


def weighted_log_loss_probs(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray | None = None,
    eps: float = 1e-15,
) -> float:
    """
    Multiclass log loss with optional per-sample weights (mean over samples).
    y_true: (N,) int in {0,1,2}
    y_prob: (N, 3) probabilities summing to 1
    """
    n = len(y_true)
    y_prob = np.clip(y_prob, eps, 1.0 - eps)
    idx = (np.arange(n), y_true)
    ce = -np.log(y_prob[idx])
    if sample_weight is None:
        return float(ce.mean())
    sample_weight = np.asarray(sample_weight, dtype=np.float64)
    return float((ce * sample_weight).sum() / sample_weight.sum())


def severity_to_weight_vector(y_true: np.ndarray) -> np.ndarray:
    """Map class index to official sample weight (1, 2, 4)."""
    w = np.array([1.0, 2.0, 4.0], dtype=np.float64)
    return w[y_true]


def competition_metric_batch(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    """Validation proxy: weighted log loss using official class sample weights."""
    sw = severity_to_weight_vector(y_true)
    return weighted_log_loss_probs(y_true, y_prob, sample_weight=sw)
