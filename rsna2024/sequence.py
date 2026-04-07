"""Optional slice-sequence modeling: embeddings along instance_number."""

from __future__ import annotations

import torch
import torch.nn as nn


class SliceEmbeddingAggregator(nn.Module):
    """
    Stack per-slice logits or features along the depth axis and pool.

    Use case: given tensor (B, S, C) where S = number of slices in series segment,
    output (B, C) logits for severity.
    """

    def __init__(self, num_classes: int = 3, hidden: int = 128, mode: str = "attention"):
        super().__init__()
        self.mode = mode
        self.proj = nn.Linear(num_classes, hidden)
        if mode == "gru":
            self.rnn = nn.GRU(hidden, 128, batch_first=True, bidirectional=True)
            # bidirectional last step: 2 * 128 = 256
            self.head = nn.Linear(256, num_classes)
        elif mode == "attention":
            self.score = nn.Linear(hidden, 1)
            self.head = nn.Linear(hidden, num_classes)
        elif mode == "mean":
            self.head = nn.Linear(hidden, num_classes)
        else:
            raise ValueError(mode)

    def forward(self, slice_logits: torch.Tensor) -> torch.Tensor:
        """
        slice_logits: (B, S, K) per-slice class logits (K=3) or probabilities.
        Returns: (B, K) aggregated logits.
        """
        h = torch.relu(self.proj(slice_logits))
        if self.mode == "mean":
            z = h.mean(dim=1)
            return self.head(z)
        if self.mode == "attention":
            w = torch.softmax(self.score(h).squeeze(-1), dim=1).unsqueeze(-1)
            z = (h * w).sum(dim=1)
            return self.head(z)
        o, _ = self.rnn(h)
        z = o[:, -1, :]
        return self.head(z)


def stack_three_slices(
    prev_arr,
    center_arr,
    next_arr,
) -> "np.ndarray":
    """Build HxWx3 from three uint8 2D arrays (2.5D)."""
    import numpy as np

    return np.stack([prev_arr, center_arr, next_arr], axis=-1)
