"""Dynamic Critical Spectral Regularization (DCSR) loss module.

Based on the theory from:
    Tatsukawa & Teramae (2025), "The cortical critical power law balances
    energy and information in an optimal fashion", PNAS.

Core idea: The eigenvalue spectrum of the covariance matrix of neural
responses follows a power law lambda_n ~ n^{-alpha}, where the critical
exponent alpha_c = 1 + 2/D (D = intrinsic dimension) optimally balances
energy and information. This module regularizes a hidden representation
toward that critical power-law spectrum.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DCSRLoss(nn.Module):
    """Spectral regularization loss that drives hidden representations
    toward the critical power-law eigenvalue spectrum.

    Given a hidden layer output H in R^{B x N}, the loss:
      1. Estimates intrinsic dimension D via TwoNN (no gradient).
      2. Computes the critical exponent alpha_c = 1 + 2/D.
      3. Builds the covariance matrix of H and extracts its eigenvalues.
      4. Penalizes deviation of the log-eigenvalue spectrum from the
         power-law target: log(lambda_n) ~ log(lambda_1) - alpha_c * log(n).

    Args:
        feature_dim: N, the feature (column) dimension of H.
        top_k: Number of top eigenvalues to include in the spectral loss.
        gamma: Scalar weight applied to the spectral loss.
        ema_beta: Exponential moving average smoothing factor for D_batch.
        eps: Small constant for numerical stability.
    """

    d_ema: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        feature_dim: int,
        top_k: int = 128,
        gamma: float = 0.1,
        ema_beta: float = 0.99,
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.top_k = top_k
        self.gamma = gamma
        self.ema_beta = ema_beta
        self.eps = eps

        # Persistent buffers (saved in state_dict, not optimized).
        self.register_buffer("d_ema", torch.tensor(feature_dim / 2.0))
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))

    # ------------------------------------------------------------------
    # TwoNN intrinsic-dimension estimator (no gradient)
    # ------------------------------------------------------------------

    def _estimate_intrinsic_dim(self, H: torch.Tensor) -> torch.Tensor:
        """Estimate intrinsic dimension of *H* using TwoNN.

        TwoNN: for each point, take the ratio r2/r1 of its 2nd-nearest
        to 1st-nearest neighbor distance.  The MLE of the intrinsic
        dimension is D = (1/B * sum log(r2/r1))^{-1}.

        Returns a **detached** scalar tensor clamped to [1, N].
        """
        _, N = H.shape
        # Pairwise L2 distances: (B, B)
        dists = torch.cdist(H, H)
        # Exclude self-distances by setting diagonal to infinity.
        dists.fill_diagonal_(float("inf"))
        # Sorted distances along each row (ascending).
        sorted_dists, _ = dists.sort(dim=1)
        r1 = sorted_dists[:, 0]  # nearest neighbor
        r2 = sorted_dists[:, 1]  # second nearest neighbor

        # MLE for intrinsic dimension.
        mu = r2 / (r1 + self.eps)
        d_batch = 1.0 / (torch.log(mu).mean())

        # Detach and clamp: dimension estimate must not propagate gradients
        # and must stay in a sensible range.
        d_batch = d_batch.detach().clamp(min=1.0, max=float(N))
        return d_batch

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, H: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the DCSR spectral regularization loss.

        Args:
            H: Hidden representation tensor of shape (B, N) where
               B = batch size and N = feature dimension.

        Returns:
            A dict with keys:
                loss        - gamma * L_spectral (scalar, with gradient).
                d_batch     - TwoNN dimension estimate for this batch.
                d_ema       - EMA-smoothed dimension estimate.
                alpha_c     - Critical exponent 1 + 2/D.
                l_spectral  - Raw spectral loss before gamma scaling.
                eigenvalues - Top-K eigenvalues (detached), for logging.
        """
        B, N = H.shape
        device = H.device
        dtype = H.dtype

        # ---- Edge case: too few samples to form a meaningful covariance ---
        if B < 3:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            return {
                "loss": zero,
                "d_batch": zero,
                "d_ema": self.d_ema.clone(),
                "alpha_c": zero,
                "l_spectral": zero,
                "eigenvalues": torch.zeros(min(N, self.top_k), device=device, dtype=dtype),
            }

        # ---- Edge case: all-zero features ----------------------------------
        if H.abs().max().item() == 0.0:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            return {
                "loss": zero,
                "d_batch": zero,
                "d_ema": self.d_ema.clone(),
                "alpha_c": zero,
                "l_spectral": zero,
                "eigenvalues": torch.zeros(min(N, self.top_k), device=device, dtype=dtype),
            }

        # ==================================================================
        # Step 1: TwoNN intrinsic dimension (detached)
        # ==================================================================
        d_batch = self._estimate_intrinsic_dim(H)

        # Update EMA buffer (in-place, no gradient).
        with torch.no_grad():
            self.step_count += 1
            self.d_ema.mul_(self.ema_beta).add_((1.0 - self.ema_beta) * d_batch)

        # ==================================================================
        # Step 2: Critical exponent (detached)
        # ==================================================================
        alpha_c = 1.0 + 2.0 / self.d_ema.detach()

        # ==================================================================
        # Step 3: Covariance matrix and eigenvalues
        # ==================================================================
        # Center the features.
        H_bar = H - H.mean(dim=0, keepdim=True)
        # Sample covariance.
        Sigma = (1.0 / (B - 1)) * H_bar.T @ H_bar
        # Small diagonal regularization for numerical stability.
        Sigma = Sigma + 1e-5 * torch.eye(N, device=device, dtype=dtype)
        # Eigendecomposition (real symmetric -> real eigenvalues).
        # Fall back to CPU for eigh when running on MPS (not yet supported).
        if Sigma.device.type == "mps":
            eigenvalues, _ = torch.linalg.eigh(Sigma.cpu())
            eigenvalues = eigenvalues.to(device)
        else:
            eigenvalues, _ = torch.linalg.eigh(Sigma)
        # eigh returns ascending order; flip to descending.
        eigenvalues = eigenvalues.flip(0)
        # Clamp to avoid log(0).
        eigenvalues = torch.clamp(eigenvalues, min=1e-8)

        # ==================================================================
        # Step 4: Spectral regularization loss
        # ==================================================================
        K = min(N, self.top_k)
        top_eigs = eigenvalues[:K]  # (K,)
        # Rank indices 1..K.
        n = torch.arange(1, K + 1, device=device, dtype=dtype)

        # Target: log(lambda_n) should equal log(lambda_1) - alpha_c * log(n).
        log_eigs = torch.log(top_eigs)
        log_lambda1 = log_eigs[0]  # log of largest eigenvalue
        target = log_lambda1 - alpha_c * torch.log(n)
        l_spectral = ((log_eigs - target) ** 2).mean()

        loss = self.gamma * l_spectral

        return {
            "loss": loss,
            "d_batch": d_batch,
            "d_ema": self.d_ema.detach().clone(),
            "alpha_c": alpha_c.detach() if isinstance(alpha_c, torch.Tensor) else torch.tensor(alpha_c, device=device, dtype=dtype),
            "l_spectral": l_spectral.detach(),
            "eigenvalues": top_eigs.detach(),
        }
