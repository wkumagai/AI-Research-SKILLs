"""VICReg covariance regularization loss module.

Based on:
    Bardes, Ponce & LeCun (2022), "VICReg: Variance-Invariance-Covariance
    Regularization for Self-Supervised Learning".

Core idea: Penalize off-diagonal elements of the covariance matrix of hidden
representations to decorrelate feature dimensions, preventing informational
collapse in learned representations.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class CovRegLoss(nn.Module):
    """VICReg covariance regularization loss.

    Given a hidden layer output H in R^{B x N}, the loss:
      1. Centers features: H_bar = H - mean(H, dim=0).
      2. Computes the sample covariance matrix.
      3. Penalizes the mean squared off-diagonal entries (VICReg style).

    Args:
        gamma: Scalar weight applied to the raw covariance loss.
        eps: Small constant for numerical stability (unused but kept
             for interface consistency with other loss modules).
    """

    def __init__(self, gamma: float = 0.1, eps: float = 1e-8) -> None:
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(self, H: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the VICReg covariance regularization loss.

        Args:
            H: Hidden representation tensor of shape (B, N) where
               B = batch size and N = feature dimension.

        Returns:
            A dict with keys:
                loss     - gamma * l_covreg (scalar, with gradient).
                l_covreg - Raw covariance regularization loss before gamma scaling.
        """
        B, N = H.shape
        device = H.device
        dtype = H.dtype

        # Edge case: fewer than 2 samples -- covariance is undefined.
        if B < 2:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            return {"loss": zero, "l_covreg": zero}

        # Center features.
        H_bar = H - H.mean(dim=0, keepdim=True)

        # Sample covariance matrix: (N, N).
        cov = (1.0 / (B - 1)) * H_bar.T @ H_bar

        # VICReg covariance term: (1/N) * sum_{i != j} cov[i,j]^2
        diag_mask = torch.eye(N, device=device, dtype=dtype)
        off_diag = cov * (1.0 - diag_mask)
        l_covreg = (1.0 / N) * (off_diag ** 2).sum()

        loss = self.gamma * l_covreg

        return {"loss": loss, "l_covreg": l_covreg.detach()}
