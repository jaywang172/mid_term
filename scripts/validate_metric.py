#!/usr/bin/env python3
"""Sanity-check weighted log loss and CrossEntropy weights."""

from __future__ import annotations

import numpy as np
import torch

from rsna2024.metrics import CLASS_WEIGHTS, competition_metric_batch, weighted_cross_entropy_logits


def main():
    rng = np.random.default_rng(0)
    n = 100
    y_true = rng.integers(0, 3, size=n)
    y_prob = rng.random((n, 3))
    y_prob /= y_prob.sum(axis=1, keepdims=True)
    m = competition_metric_batch(y_true, y_prob)
    print("sample weighted_log_loss:", m)

    logits = torch.randn(n, 3)
    targets = torch.tensor(y_true, dtype=torch.long)
    loss = weighted_cross_entropy_logits(logits, targets)
    print("weighted CE (single batch mean):", loss.item())
    print("CLASS_WEIGHTS:", CLASS_WEIGHTS.tolist())


if __name__ == "__main__":
    main()
