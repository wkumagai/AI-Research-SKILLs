"""Balanced Softmax Cross-Entropy loss for long-tail recognition.

Adds log(class_frequency) as a bias to logits before the standard softmax,
which compensates for class imbalance by adjusting the decision boundary
proportionally to the prior class distribution.

Reference:
    Ren et al. (2020), "Balanced Meta-Softmax for Long-Tailed Visual
    Recognition", NeurIPS 2020.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BalancedSoftmaxLoss(nn.Module):
    """Balanced Softmax cross-entropy loss.

    Args:
        cls_num_list: List of per-class sample counts (length = num_classes).
    """

    def __init__(self, cls_num_list: list[int]) -> None:
        super().__init__()
        freq = torch.tensor(cls_num_list, dtype=torch.float32)
        freq = freq / freq.sum()
        # log(class_freq) bias added to logits.
        log_freq = torch.log(freq.clamp(min=1e-12))
        self.register_buffer("log_freq", log_freq)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute balanced softmax loss.

        Args:
            logits: Raw model outputs, shape (B, C).
            targets: Ground-truth class indices, shape (B,).

        Returns:
            Scalar loss tensor.
        """
        adjusted_logits = logits + self.log_freq.unsqueeze(0)
        return F.cross_entropy(adjusted_logits, targets)
