"""Logit-Adjusted Cross-Entropy loss for long-tail recognition.

Subtracts tau * log(class_prior) from logits before the standard cross-entropy,
achieving Fisher-consistent (Bayes-optimal) classification under class
imbalance when tau = 1.

Reference:
    Menon et al. (2021), "Long-tail learning via logit adjustment",
    ICLR 2021.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LogitAdjustedLoss(nn.Module):
    """Logit-adjusted cross-entropy loss.

    Args:
        cls_num_list: List of per-class sample counts (length = num_classes).
        tau: Temperature scaling for the log-prior adjustment. Default 1.0.
    """

    def __init__(self, cls_num_list: list[int], tau: float = 1.0) -> None:
        super().__init__()
        self.tau = tau
        freq = torch.tensor(cls_num_list, dtype=torch.float32)
        prior = freq / freq.sum()
        log_prior = torch.log(prior.clamp(min=1e-12))
        self.register_buffer("log_prior", log_prior)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Compute logit-adjusted loss.

        Args:
            logits: Raw model outputs, shape (B, C).
            targets: Ground-truth class indices, shape (B,).

        Returns:
            Scalar loss tensor.
        """
        adjusted_logits = logits - self.tau * self.log_prior.unsqueeze(0)
        return F.cross_entropy(adjusted_logits, targets)
