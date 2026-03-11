"""VCReg (Variance-Covariance Regularization) loss module.

Based on:
    Zhu et al. (ICLR 2024), applying VICReg's variance and covariance terms
    to intermediate representations in supervised learning.

Core idea: Combine two complementary objectives on hidden representations:
  - Variance term: Hinge loss on per-dimension standard deviation to prevent
    dimensional collapse (keep each feature dimension active).
  - Covariance term: Penalize off-diagonal covariance to decorrelate features
    (same as DeCov / VICReg covariance).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class VCRegLoss(nn.Module):
    """Variance-Covariance Regularization loss (VCReg).

    Given a hidden layer output H in R^{B x D}, the loss:
      1. Variance: Computes per-dimension std and applies a hinge loss to
         encourage std >= std_threshold.
      2. Covariance: Centers features, computes the sample covariance matrix,
         and penalizes the mean squared off-diagonal entries.
      3. Total: gamma_var * L_var + gamma_cov * L_cov.

    Args:
        gamma_var: Scalar weight for the variance term.
        gamma_cov: Scalar weight for the covariance term.
        std_threshold: Target minimum standard deviation per dimension.
        eps: Small constant for numerical stability in std computation.
    """

    def __init__(
        self,
        gamma_var: float = 0.05,
        gamma_cov: float = 0.05,
        std_threshold: float = 1.0,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.gamma_var = gamma_var
        self.gamma_cov = gamma_cov
        self.std_threshold = std_threshold
        self.eps = eps

    def forward(self, H: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the VCReg loss.

        Args:
            H: Hidden representation tensor of shape (B, D) where
               B = batch size and D = feature dimension.

        Returns:
            A dict with keys:
                loss  - gamma_var * l_var + gamma_cov * l_cov (scalar, with gradient).
                l_var - Raw variance hinge loss before gamma scaling.
                l_cov - Raw covariance loss before gamma scaling.
        """
        B, D = H.shape
        device = H.device
        dtype = H.dtype

        # Edge case: fewer than 2 samples -- variance/covariance undefined.
        if B < 2:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            return {"loss": zero, "l_var": zero, "l_cov": zero}

        # ---- Variance term ----
        # Per-dimension standard deviation (unbiased, ddof=1).
        std_per_dim = torch.sqrt(H.var(dim=0, unbiased=True) + self.eps)
        # Hinge loss: penalize dimensions whose std is below the threshold.
        l_var = torch.clamp(self.std_threshold - std_per_dim, min=0.0).mean()

        # ---- Covariance term ----
        # Center features.
        H_bar = H - H.mean(dim=0, keepdim=True)
        # Sample covariance matrix: (D, D).
        cov = (1.0 / (B - 1)) * H_bar.T @ H_bar
        # Penalize off-diagonal entries: (1/D) * sum_{i != j} C_{ij}^2.
        diag_mask = torch.eye(D, device=device, dtype=dtype)
        off_diag = cov * (1.0 - diag_mask)
        l_cov = (1.0 / D) * (off_diag ** 2).sum()

        # ---- Total ----
        loss = self.gamma_var * l_var + self.gamma_cov * l_cov

        return {
            "loss": loss,
            "l_var": l_var.detach(),
            "l_cov": l_cov.detach(),
        }
