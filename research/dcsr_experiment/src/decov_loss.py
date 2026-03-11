"""DeCov regularization loss module.

Based on:
    Cogswell et al. (2015), "Reducing Overfitting in Deep Networks by
    Decorrelating Representations".

Core idea: Penalize off-diagonal elements of the covariance matrix of hidden
representations to encourage decorrelated features, reducing co-adaptation
and overfitting.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DeCovLoss(nn.Module):
    """Decorrelation regularization loss (DeCov).

    Given a hidden layer output H in R^{B x N}, the loss:
      1. Centers features: H_bar = H - mean(H, dim=0).
      2. Computes the sample covariance matrix.
      3. Penalizes the Frobenius norm of the off-diagonal entries.

    Args:
        gamma: Scalar weight applied to the raw DeCov loss.
        eps: Small constant for numerical stability (unused but kept
             for interface consistency with other loss modules).
    """

    def __init__(self, gamma: float = 0.1, eps: float = 1e-8) -> None:
        super().__init__()
        self.gamma = gamma
        self.eps = eps

    def forward(self, H: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the DeCov regularization loss.

        Args:
            H: Hidden representation tensor of shape (B, N) where
               B = batch size and N = feature dimension.

        Returns:
            A dict with keys:
                loss    - gamma * l_decov (scalar, with gradient).
                l_decov - Raw DeCov loss before gamma scaling.
        """
        B, N = H.shape
        device = H.device
        dtype = H.dtype

        # Edge case: fewer than 2 samples -- covariance is undefined.
        if B < 2:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            return {"loss": zero, "l_decov": zero}

        # Center features.
        H_bar = H - H.mean(dim=0, keepdim=True)

        # Sample covariance matrix: (N, N).
        cov = (1.0 / (B - 1)) * H_bar.T @ H_bar

        # Zero out the diagonal to isolate off-diagonal entries.
        diag_mask = torch.eye(N, device=device, dtype=dtype)
        off_diag = cov * (1.0 - diag_mask)

        # DeCov loss: 0.5 * ||off_diag||_F^2 / N
        l_decov = 0.5 * (off_diag ** 2).sum() / N

        loss = self.gamma * l_decov

        return {"loss": loss, "l_decov": l_decov.detach()}
