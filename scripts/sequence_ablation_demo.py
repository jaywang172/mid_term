#!/usr/bin/env python3
"""Forward-pass demo for SliceEmbeddingAggregator (slice sequence -> pooled logits)."""

from __future__ import annotations

import torch

from rsna2024.sequence import SliceEmbeddingAggregator


def main():
    for mode in ("mean", "attention", "gru"):
        m = SliceEmbeddingAggregator(num_classes=3, mode=mode)
        x = torch.randn(4, 11, 3)  # B, slices, classes (e.g. per-slice logits)
        y = m(x)
        assert y.shape == (4, 3), y.shape
        print(mode, "out", y.shape)
    print("ok")


if __name__ == "__main__":
    main()
