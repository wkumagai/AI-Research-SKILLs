"""Dynamic Critical Spectral Regularization v2 (DCSRv2) loss module.

Builds on the original DCSR (v1) with five key improvements:
  1. Loss normalization: scale-invariant spectral loss via log-eigenvalue variance.
  2. Dual-objective loss: spectral shape + explicit decorrelation.
  3. Alternative spectral distances: Wasserstein and alpha regression options.
  4. Multi-layer spectral regularization: apply to multiple transformer blocks.
  5. TwoNN stabilization: buffered dimension estimation and alpha warmup scheduling.

Based on the theory from:
    Tatsukawa & Teramae (2025), "The cortical critical power law balances
    energy and information in an optimal fashion", PNAS.
"""

from __future__ import annotations

from collections import deque
from typing import Literal

import torch
import torch.nn as nn


class DCSRv2Loss(nn.Module):
    """Spectral regularization loss v2 with improved stability and dual objectives.

    Combines power-law spectral shaping with explicit decorrelation, offering
    three loss formulations (normalized MSE, Wasserstein, alpha regression),
    buffered TwoNN dimension estimation, and alpha warmup scheduling.

    Args:
        feature_dim: N, the feature (column) dimension of H.
        top_k: Number of top eigenvalues to include in the spectral loss.
        gamma_shape: Weight for the spectral shape loss component.
        gamma_decor: Weight for the decorrelation loss component.
        ema_beta: Exponential moving average smoothing factor for D_batch.
        eps: Small constant for numerical stability.
        loss_type: One of 'normalized_mse', 'wasserstein', 'alpha_regression',
            'stein', 'stein_diag', 'stein_proj'.
        use_dual_objective: Whether to include the decorrelation term.
        dim_buffer_size: Number of batches to accumulate for TwoNN stabilization.
        alpha_warmup_steps: Number of forward steps to warm up alpha_c from
            alpha_init toward the theoretical value.
        alpha_init: Starting value of alpha_c during warmup.
        stein_covbuf_batches: Number of prior batches to buffer for full-rank
            covariance in Stein mode (0 = disabled).
        stein_gamma_warmup_steps: Steps to linearly warm up Stein gamma from 0.
        stein_target_tail_k: Flatten target eigenvalues beyond this rank (0 = off).
        stein_target_mix_rho: Mix ratio for target: 1.0 = pure power-law, <1 mixes with I/N.
        stein_jitter: Jitter added to covariance for regularization.
        stein_proj_dim: Projection dimension for stein_proj mode (fixed random
            orthogonal projection from N to stein_proj_dim).
    """

    d_ema: torch.Tensor
    step_count: torch.Tensor

    def __init__(
        self,
        feature_dim: int,
        top_k: int = 128,
        gamma_shape: float = 0.1,
        gamma_decor: float = 0.05,
        ema_beta: float = 0.99,
        eps: float = 1e-8,
        loss_type: Literal["normalized_mse", "wasserstein", "alpha_regression", "stein", "stein_diag", "stein_proj", "kl_eig", "gaussian_kl", "kl_eigvals", "stein_diagonal", "stein_full"] = "normalized_mse",
        use_dual_objective: bool = True,
        dim_buffer_size: int = 4,
        alpha_warmup_steps: int = 1000,
        alpha_init: float = 1.5,
        stein_covbuf_batches: int = 0,
        stein_gamma_warmup_steps: int = 0,
        stein_target_tail_k: int = 0,
        stein_target_mix_rho: float = 1.0,
        stein_jitter: float = 1e-5,
        stein_proj_dim: int = 64,
        # Alpha mode control.
        alpha_mode: str = "dynamic",  # "dynamic", "fixed", "shuffled", "random"
        fixed_alpha: float = 1.5,
        alpha_range_lo: float = 1.0,
        alpha_range_hi: float = 2.5,
        # Target spectrum shape.
        target_shape: str = "power_law",  # "power_law", "flat", "exponential", "random_monotone"
        # Covariance shrinkage.
        cov_shrinkage: str = "none",  # "none", "ridge", "ledoit_wolf"
        cov_shrinkage_eps: float = 1e-3,
    ) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.top_k = top_k
        self.gamma_shape = gamma_shape
        self.gamma_decor = gamma_decor
        self.ema_beta = ema_beta
        self.eps = eps
        self.loss_type = loss_type
        self.use_dual_objective = use_dual_objective
        self.dim_buffer_size = dim_buffer_size
        self.alpha_warmup_steps = alpha_warmup_steps
        self.alpha_init = alpha_init
        self.cov_shrinkage = cov_shrinkage
        self.cov_shrinkage_eps = cov_shrinkage_eps

        # Alpha mode parameters.
        self.alpha_mode = alpha_mode
        self.fixed_alpha = fixed_alpha
        self.alpha_range_lo = alpha_range_lo
        self.alpha_range_hi = alpha_range_hi

        # Target spectrum shape.
        self.target_shape = target_shape

        # For "shuffled" mode: a fixed pool of alpha values drawn at init.
        if alpha_mode == "shuffled":
            import numpy as _np
            self._shuffled_pool = _np.linspace(alpha_range_lo, alpha_range_hi, 20).tolist()

        # For "random_monotone" target: generate a fixed sorted-descending spectrum at init.
        if target_shape == "random_monotone":
            import numpy as _np
            rng = _np.random.RandomState(42)
            raw = rng.rand(max(top_k, feature_dim))
            raw.sort()
            self._random_monotone_spectrum = torch.tensor(
                raw[::-1].copy(), dtype=torch.float32,
            )

        # Persistent buffers (saved in state_dict, not optimized).
        self.register_buffer("d_ema", torch.tensor(feature_dim / 2.0))
        self.register_buffer("step_count", torch.tensor(0, dtype=torch.long))

        # Stein covariance buffer parameters.
        self.stein_covbuf_batches = stein_covbuf_batches
        self.stein_gamma_warmup_steps = stein_gamma_warmup_steps
        self.stein_target_tail_k = stein_target_tail_k
        self.stein_target_mix_rho = stein_target_mix_rho
        self.stein_jitter = stein_jitter
        self.stein_proj_dim = stein_proj_dim

        # Fixed random orthogonal projection for stein_proj mode.
        if loss_type == "stein_proj" and stein_proj_dim > 0:
            P = torch.randn(feature_dim, stein_proj_dim)
            P, _ = torch.linalg.qr(P)  # orthogonalize columns
            self.register_buffer("_proj_matrix", P)

        # Covariance buffer for Stein mode (stores detached hidden reps from prior batches).
        self._cov_buffer: deque[torch.Tensor] = deque(
            maxlen=max(stein_covbuf_batches, 1) if stein_covbuf_batches > 0 else 1
        )
        # Note: when stein_covbuf_batches == 0, buffer is never used.

        # TwoNN dimension buffer for stabilization (not saved in state_dict).
        self._dim_buffer: deque[float] = deque(maxlen=dim_buffer_size)

    # ------------------------------------------------------------------
    # TwoNN intrinsic-dimension estimator (no gradient)
    # ------------------------------------------------------------------

    def _estimate_intrinsic_dim(self, H: torch.Tensor) -> torch.Tensor:
        """Estimate intrinsic dimension of *H* using TwoNN.

        TwoNN: for each point, take the ratio r2/r1 of its 2nd-nearest
        to 1st-nearest neighbor distance.  The MLE of the intrinsic
        dimension is D = (1/B * sum log(r2/r1))^{-1}.

        Uses a rolling buffer of recent estimates for stabilization.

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

        # Detach and clamp.
        d_batch = d_batch.detach().clamp(min=1.0, max=float(N))

        # Accumulate into buffer for stabilization.
        self._dim_buffer.append(d_batch.item())

        # Return the mean of buffered estimates for stability.
        if len(self._dim_buffer) > 1:
            d_stable = sum(self._dim_buffer) / len(self._dim_buffer)
            d_batch = torch.tensor(d_stable, device=H.device, dtype=H.dtype)

        return d_batch

    # ------------------------------------------------------------------
    # Alpha scheduling
    # ------------------------------------------------------------------

    def _get_scheduled_alpha(self, alpha_theoretical: torch.Tensor) -> torch.Tensor:
        """Compute the scheduled alpha_c value, linearly interpolating from
        alpha_init toward the theoretical value over warmup_steps.

        Args:
            alpha_theoretical: The theoretical alpha_c = 1 + 2/D.

        Returns:
            Scheduled alpha_c (detached scalar tensor).
        """
        if self.alpha_warmup_steps <= 0:
            return alpha_theoretical

        progress = min(1.0, self.step_count.item() / self.alpha_warmup_steps)
        alpha_scheduled = self.alpha_init + (alpha_theoretical.item() - self.alpha_init) * progress
        return torch.tensor(alpha_scheduled, device=alpha_theoretical.device, dtype=alpha_theoretical.dtype)

    # ------------------------------------------------------------------
    # Spectral loss variants
    # ------------------------------------------------------------------

    def _normalized_mse_loss(
        self, log_eigs: torch.Tensor, target: torch.Tensor,
    ) -> torch.Tensor:
        """Improvement 1: Normalized MSE spectral loss.

        Divides the raw MSE by the variance of log-eigenvalues for
        scale invariance.
        """
        l_raw = ((log_eigs - target) ** 2).mean()
        log_var = torch.var(log_eigs).detach() + self.eps
        return l_raw / log_var

    def _wasserstein_loss(
        self, eigenvalues: torch.Tensor, target_eigs: torch.Tensor, K: int,
    ) -> torch.Tensor:
        """Improvement 3a: Wasserstein (earth mover) distance between
        the normalized eigenvalue distribution and the target distribution.
        """
        top_eigs = eigenvalues[:K]
        p = top_eigs / (top_eigs.sum() + self.eps)
        q = target_eigs / (target_eigs.sum() + self.eps)
        P = torch.cumsum(p, dim=0)
        Q = torch.cumsum(q, dim=0)
        return torch.abs(P - Q).mean()

    def _alpha_regression_loss(
        self, top_eigs: torch.Tensor, alpha_c: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Improvement 3b: Direct regression of the estimated power-law
        exponent toward alpha_c.

        Returns (loss, alpha_hat).
        """
        K = top_eigs.shape[0]
        n = torch.arange(1, K + 1, device=top_eigs.device, dtype=top_eigs.dtype)
        log_n = torch.log(n)
        log_eig = torch.log(top_eigs)

        # Least-squares slope estimation.
        n_mean = log_n.mean()
        e_mean = log_eig.mean()
        alpha_hat = -((log_n - n_mean) * (log_eig - e_mean)).sum() / (
            (log_n - n_mean) ** 2
        ).sum()

        l_alpha = (alpha_hat - alpha_c) ** 2
        return l_alpha, alpha_hat

    # ------------------------------------------------------------------
    # Decorrelation loss
    # ------------------------------------------------------------------

    def _decorrelation_loss(self, H_bar: torch.Tensor, N: int) -> torch.Tensor:
        """Improvement 2: Off-diagonal Frobenius norm decorrelation term.

        Computes (1/N) * ||off_diag(Cov)||_F^2.
        """
        B = H_bar.shape[0]
        cov = (1.0 / (B - 1)) * H_bar.T @ H_bar
        device = H_bar.device
        dtype = H_bar.dtype
        diag_mask = torch.eye(N, device=device, dtype=dtype)
        off_diag = cov * (1.0 - diag_mask)
        return (off_diag ** 2).sum() / N

    # ------------------------------------------------------------------
    # Stein divergence helpers (Route A)
    # ------------------------------------------------------------------

    def _safe_logdet_spd(self, A: torch.Tensor, jitter: float = 1e-6) -> torch.Tensor:
        """Stable logdet for SPD matrix A using Cholesky; increases jitter if needed."""
        I = torch.eye(A.shape[-1], device=A.device, dtype=A.dtype)
        for k in range(6):
            Aj = A + (jitter * (10 ** k)) * I
            try:
                L = torch.linalg.cholesky(Aj)
                return 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum()
            except RuntimeError:
                continue
        # last resort
        sign, logabsdet = torch.linalg.slogdet(A + (jitter * (10 ** 6)) * I)
        if torch.any(sign <= 0):
            raise RuntimeError("logdet failed: matrix not SPD even after jitter.")
        return logabsdet

    def _stein_divergence(self, A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        """Stein divergence (Jensen-Bregman LogDet) between SPD matrices A and B."""
        M = 0.5 * (A + B)
        val = self._safe_logdet_spd(M) - 0.5 * self._safe_logdet_spd(A) - 0.5 * self._safe_logdet_spd(B)
        return torch.clamp(val, min=0.0)

    def _diag_stein_divergence(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        """Diagonal Stein divergence between two probability vectors p and q.

        DiagStein(p,q) = sum_i [log((p_i+q_i)/2) - 0.5*log(p_i) - 0.5*log(q_i)]

        This is the Jensen-Shannon-like divergence applied element-wise on
        eigenvalue distributions, avoiding full-matrix logdet/inverse.
        """
        p = torch.clamp(p, min=self.eps)
        q = torch.clamp(q, min=self.eps)
        m = 0.5 * (p + q)
        val = (torch.log(m) - 0.5 * torch.log(p) - 0.5 * torch.log(q)).sum()
        return torch.clamp(val, min=0.0)

    def _kl_eig_loss(self, top_eigs: torch.Tensor, alpha_c: torch.Tensor) -> torch.Tensor:
        """KL divergence between normalized eigenvalue distribution and power-law target.

        KL(p||q) = sum_i p_i * log(p_i / q_i)
        where p = normalized top-K eigenvalues, q = normalized power-law target.
        """
        K = top_eigs.shape[0]
        p = top_eigs / (top_eigs.sum() + self.eps)
        # Power-law target.
        idx = torch.arange(1, K + 1, device=top_eigs.device, dtype=top_eigs.dtype)
        q = idx.pow(-alpha_c)
        q = q / (q.sum() + self.eps)
        # KL divergence.
        p = torch.clamp(p, min=self.eps)
        q = torch.clamp(q, min=self.eps)
        return (p * torch.log(p / q)).sum()

    def _target_cov_diag(self, N: int, alpha_c: torch.Tensor) -> torch.Tensor:
        """Build diagonal target covariance Sigma* with trace=1.

        Supports:
        - Power-law base: s_i proportional to i^{-alpha_c}
        - Tail flattening: for i > tail_k, set s_i = s_{tail_k} (avoids near-zero targets)
        - Identity mixing: Sigma* = (1-rho)*I/N + rho*diag(s) (smooths target toward isotropic)
        """
        idx = torch.arange(1, N + 1, device=alpha_c.device, dtype=alpha_c.dtype)
        s = idx.pow(-alpha_c)

        # Optional tail flattening.
        tail_k = self.stein_target_tail_k
        if tail_k > 0 and tail_k < N:
            s[tail_k:] = s[tail_k - 1]  # flatten tail to value at tail_k

        # Normalize to trace=1.
        s = s / (s.sum() + self.eps)
        s = torch.clamp(s, min=self.eps)

        # Optional identity mixing.
        rho = self.stein_target_mix_rho
        if rho < 1.0:
            uniform = torch.ones_like(s) / N
            s = (1.0 - rho) * uniform + rho * s
            s = s / (s.sum() + self.eps)  # re-normalize after mixing

        return torch.diag(s)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, H: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute the DCSRv2 regularization loss.

        Args:
            H: Hidden representation tensor of shape (B, N) where
               B = batch size and N = feature dimension.

        Returns:
            A dict with keys:
                loss        - Total weighted loss (scalar, with gradient).
                l_shape     - Spectral shape loss component (detached).
                l_decor     - Decorrelation loss component (detached).
                d_batch     - TwoNN dimension estimate for this batch.
                d_ema       - EMA-smoothed dimension estimate.
                alpha_c     - (Scheduled) critical exponent.
                alpha_hat   - Estimated power-law exponent (alpha_regression only).
                l_spectral  - Raw spectral loss before weighting.
                eigenvalues - Top-K eigenvalues (detached), for logging.
        """
        B, N = H.shape
        device = H.device
        dtype = H.dtype

        # ---- Edge case: too few samples to form a meaningful covariance ---
        if B < 3:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            return self._zero_result(zero, N, device, dtype)

        # ---- Edge case: all-zero features ----------------------------------
        if H.abs().max().item() == 0.0:
            zero = torch.tensor(0.0, device=device, dtype=dtype)
            return self._zero_result(zero, N, device, dtype)

        # ==================================================================
        # Step 1: TwoNN intrinsic dimension (detached, buffered)
        # ==================================================================
        d_batch = self._estimate_intrinsic_dim(H)

        # Update EMA buffer (in-place, no gradient).
        with torch.no_grad():
            self.step_count += 1
            self.d_ema.mul_(self.ema_beta).add_((1.0 - self.ema_beta) * d_batch)

        # ==================================================================
        # Step 2: Critical exponent with alpha scheduling / mode selection
        # ==================================================================
        if self.alpha_mode == "fixed":
            alpha_c = torch.tensor(self.fixed_alpha, device=device, dtype=dtype)
        elif self.alpha_mode == "shuffled":
            import random
            alpha_c = torch.tensor(random.choice(self._shuffled_pool), device=device, dtype=dtype)
        elif self.alpha_mode == "random":
            alpha_val = self.alpha_range_lo + (self.alpha_range_hi - self.alpha_range_lo) * torch.rand(1).item()
            alpha_c = torch.tensor(alpha_val, device=device, dtype=dtype)
        else:
            # "dynamic" mode: original TwoNN-based alpha with scheduling.
            alpha_theoretical = 1.0 + 2.0 / self.d_ema.detach()
            alpha_c = self._get_scheduled_alpha(alpha_theoretical)

        # ==================================================================
        # Step 3: Covariance matrix and eigenvalues
        # ==================================================================
        H_bar = H - H.mean(dim=0, keepdim=True)
        Sigma = (1.0 / (B - 1)) * H_bar.T @ H_bar
        Sigma = Sigma + 1e-5 * torch.eye(N, device=device, dtype=dtype)

        # Apply covariance shrinkage.
        if self.cov_shrinkage == "ridge":
            Sigma = Sigma + self.cov_shrinkage_eps * torch.eye(N, device=device, dtype=dtype)
        elif self.cov_shrinkage == "ledoit_wolf":
            # Ledoit-Wolf optimal shrinkage (Oracle Approximating Shrinkage).
            n_lw, p_lw = H.shape  # H is the hidden features used to compute cov
            # Target: scaled identity.
            mu = torch.trace(Sigma) / p_lw
            delta = Sigma - mu * torch.eye(p_lw, device=device, dtype=dtype)
            # Shrinkage intensity (simplified analytical formula).
            delta_sq = (delta ** 2).sum() / p_lw
            # Estimate optimal shrinkage.
            rho = min(1.0, (delta_sq / ((n_lw - 1) * p_lw)).item())
            Sigma = (1 - rho) * Sigma + rho * mu * torch.eye(p_lw, device=device, dtype=dtype)

        # Trace-normalized covariance for scale-invariant Stein divergence.
        Sigma_tr = torch.trace(Sigma).detach() + self.eps
        Sigma_tilde = Sigma / Sigma_tr

        # Stabilize Sigma before eigendecomposition: add a small diagonal
        # jitter proportional to the trace.  This prevents eigh from failing
        # with ill-conditioned matrices (common with exponential target shapes
        # that produce extreme eigenvalue spreads).
        _jitter = max(self.eps, 1e-6) * (torch.trace(Sigma).detach() / Sigma.shape[0])
        Sigma = Sigma + _jitter * torch.eye(Sigma.shape[0], device=device, dtype=dtype)

        # Fall back to CPU for eigh when running on MPS (not yet supported).
        try:
            if Sigma.device.type == "mps":
                eigenvalues, _ = torch.linalg.eigh(Sigma.cpu())
                eigenvalues = eigenvalues.to(device)
            else:
                eigenvalues, _ = torch.linalg.eigh(Sigma)
        except torch._C._LinAlgError:
            # eigh failed (ill-conditioned matrix); fall back to SVD which is
            # more numerically robust.  For a symmetric PSD matrix the singular
            # values equal the eigenvalues.
            if Sigma.device.type == "mps":
                _, eigenvalues, _ = torch.linalg.svd(Sigma.cpu())
                eigenvalues = eigenvalues.to(device)
            else:
                _, eigenvalues, _ = torch.linalg.svd(Sigma)

        # eigh returns ascending order; flip to descending.
        eigenvalues = eigenvalues.flip(0)
        eigenvalues = torch.clamp(eigenvalues, min=1e-8)

        # ==================================================================
        # Step 4: Spectral shape loss (one of three modes)
        # ==================================================================
        K = min(N, self.top_k)
        top_eigs = eigenvalues[:K]
        n = torch.arange(1, K + 1, device=device, dtype=dtype)

        log_eigs = torch.log(top_eigs)
        log_lambda1 = log_eigs[0]

        # Build target eigenvalue spectrum based on target_shape.
        if self.target_shape == "flat":
            # All eigenvalues equal: flat spectrum matching total variance.
            target = log_lambda1 * torch.ones(K, device=device, dtype=dtype)
        elif self.target_shape == "exponential":
            # Exponential decay: lambda_i = lambda_1 * exp(-beta * (i-1)).
            # Choose beta so that sum of target matches sum of top_eigs (same total variance).
            beta = alpha_c  # use alpha_c as the decay rate
            target_raw = torch.exp(-beta * (n - 1))
            # Scale so the first eigenvalue matches.
            target = log_lambda1 + torch.log(target_raw / target_raw[0])
        elif self.target_shape == "random_monotone":
            # Use pre-generated fixed monotone-decreasing spectrum.
            rm_spec = self._random_monotone_spectrum[:K].to(device=device, dtype=dtype)
            # Scale so first eigenvalue matches.
            target = log_lambda1 + torch.log(rm_spec / rm_spec[0])
        else:
            # "power_law" (default): lambda_n = lambda_1 * n^{-alpha_c}.
            target = log_lambda1 - alpha_c * torch.log(n)

        # Default alpha_hat placeholder.
        alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)

        # Stein diagnostic variables (defaults for non-stein modes).
        stein_b_eff = B
        stein_warmup_frac = 1.0

        if self.loss_type == "stein":
            # -- Covariance buffer: concatenate detached prior batches for full-rank cov --
            if self.stein_covbuf_batches > 0 and len(self._cov_buffer) > 0:
                buf_list = list(self._cov_buffer)  # detached tensors
                H_cov = torch.cat(buf_list + [H], dim=0)  # (B_eff, N) -- only H has grad
            else:
                H_cov = H  # no buffer, use current batch only

            B_eff = H_cov.shape[0]

            # Center and compute covariance from combined data.
            H_cov_bar = H_cov - H_cov.mean(dim=0, keepdim=True)
            jitter = self.stein_jitter
            Sigma_buf = (1.0 / (B_eff - 1)) * H_cov_bar.T @ H_cov_bar
            Sigma_buf = Sigma_buf + jitter * torch.eye(N, device=device, dtype=dtype)

            # Trace-normalize (detach trace to avoid feedback).
            Sigma_buf_tr = torch.trace(Sigma_buf).detach() + self.eps
            Sigma_tilde_buf = Sigma_buf / Sigma_buf_tr

            # Build target with tail flattening and identity mixing.
            Sigma_star = self._target_cov_diag(N, alpha_c)

            # Compute Stein divergence.
            l_shape_val = self._stein_divergence(Sigma_tilde_buf, Sigma_star)

            # Gamma warmup for Stein.
            if self.stein_gamma_warmup_steps > 0:
                warmup_frac = min(1.0, self.step_count.item() / self.stein_gamma_warmup_steps)
            else:
                warmup_frac = 1.0

            # Apply Stein-specific gamma warmup to the shape loss.
            l_shape_val = l_shape_val * warmup_frac

            alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)

            # Append current batch to buffer (detached, for next forward call).
            if self.stein_covbuf_batches > 0:
                self._cov_buffer.append(H.detach())

            # Store diagnostics.
            stein_b_eff = B_eff
            stein_warmup_frac = warmup_frac
        elif self.loss_type == "stein_diag":
            # Diagonal Stein on normalized top-K eigenvalues.
            K_diag = min(N, self.top_k)
            p = top_eigs / (top_eigs.sum() + self.eps)
            # Build K-dim target from power-law.
            idx_k = torch.arange(1, K_diag + 1, device=device, dtype=dtype)
            q = idx_k.pow(-alpha_c)
            q = q / (q.sum() + self.eps)
            l_shape_val = self._diag_stein_divergence(p, q) / K_diag
            alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)
        elif self.loss_type == "stein_proj":
            # Project features to K dimensions with fixed random orthogonal projection.
            K_proj = self.stein_proj_dim
            H_proj = H_bar @ self._proj_matrix  # (B, K_proj)
            Sigma_proj = (1.0 / (B - 1)) * H_proj.T @ H_proj
            jitter = self.stein_jitter
            Sigma_proj = Sigma_proj + jitter * torch.eye(K_proj, device=device, dtype=dtype)
            # Trace-normalize.
            Sigma_proj_tr = torch.trace(Sigma_proj).detach() + self.eps
            Sigma_proj_tilde = Sigma_proj / Sigma_proj_tr
            # Build K_proj-dimensional target.
            idx_proj = torch.arange(1, K_proj + 1, device=device, dtype=dtype)
            s_proj = idx_proj.pow(-alpha_c)
            s_proj = s_proj / (s_proj.sum() + self.eps)
            Sigma_star_proj = torch.diag(s_proj)
            # Full-matrix Stein in projected space (K_proj x K_proj, guaranteed full-rank if B > K_proj).
            l_shape_val = self._stein_divergence(Sigma_proj_tilde, Sigma_star_proj) / K_proj
            alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)
        elif self.loss_type == "kl_eig":
            # KL divergence on normalized top-K eigenvalue distributions.
            l_shape_val = self._kl_eig_loss(top_eigs, alpha_c)
            alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)
        elif self.loss_type == "gaussian_kl":
            # Unified Gaussian KL: KL( N(0,Sigma_tilde) || N(0,Sigma_star) )
            # = 0.5 * ( tr(Sigma_star^{-1} Sigma_tilde) - logdet(Sigma_star^{-1} Sigma_tilde) - N )
            # Since Sigma_star is diagonal, Sigma_star^{-1} is easy to compute.
            Sigma_star = self._target_cov_diag(N, alpha_c)
            s_star = torch.diag(Sigma_star)  # (N,)
            s_star_inv = 1.0 / (s_star + self.eps)  # (N,)

            # tr(Sigma_star^{-1} @ Sigma_tilde)
            # = sum_ij (Sigma_star^{-1})_ij * Sigma_tilde_ji
            # Since Sigma_star^{-1} is diagonal: = sum_i s_star_inv_i * Sigma_tilde_ii
            trace_term = (s_star_inv * torch.diag(Sigma_tilde)).sum()

            # logdet(Sigma_tilde) - logdet(Sigma_star)
            logdet_tilde = self._safe_logdet_spd(Sigma_tilde)
            logdet_star = torch.log(s_star + self.eps).sum()
            logdet_ratio = logdet_tilde - logdet_star

            l_shape_val = 0.5 * (trace_term - logdet_ratio - N)
            l_shape_val = torch.clamp(l_shape_val, min=0.0) / N  # normalize by dimension
            alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)
        elif self.loss_type == "kl_eigvals":
            # KL(p_target || p_observed) on normalized top-K eigenvalue distributions.
            p_obs = top_eigs / (top_eigs.sum() + self.eps)
            idx_kl = torch.arange(1, K + 1, device=device, dtype=dtype)
            p_tar = idx_kl.pow(-alpha_c)
            p_tar = p_tar / (p_tar.sum() + self.eps)
            p_obs = torch.clamp(p_obs, min=self.eps)
            p_tar = torch.clamp(p_tar, min=self.eps)
            l_shape_val = (p_tar * torch.log(p_tar / p_obs)).sum()
            alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)
        elif self.loss_type == "stein_diagonal":
            # Stein divergence using only diagonal entries of covariance.
            # S_diag = sum(s_tar/s_obs) - sum(log(s_tar/s_obs)) - d
            # where s_obs = diag(Sigma_tilde), s_tar = diag(Sigma_star).
            Sigma_star = self._target_cov_diag(N, alpha_c)
            s_tar = torch.diag(Sigma_star)
            s_obs = torch.diag(Sigma_tilde)
            s_obs = torch.clamp(s_obs, min=self.eps)
            ratio = s_tar / s_obs
            l_shape_val = (ratio.sum() - torch.log(ratio).sum() - N) / N
            l_shape_val = torch.clamp(l_shape_val, min=0.0)
            alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)
        elif self.loss_type == "stein_full":
            # Full Stein divergence: tr(Sigma_star @ Sigma^{-1}) - log det(Sigma_star @ Sigma^{-1}) - d
            # Since Sigma_star is diagonal, Sigma_star^{-1} is trivial, but we need Sigma_tilde^{-1}.
            Sigma_star = self._target_cov_diag(N, alpha_c)
            # Solve Sigma_tilde^{-1} @ Sigma_star via solve: X = Sigma_tilde \ Sigma_star
            # Then tr(Sigma_star @ Sigma_tilde^{-1}) = tr(X^T) = tr(X) since Sigma_tilde is symmetric.
            jitter_eye = self.stein_jitter * torch.eye(N, device=device, dtype=dtype)
            Sigma_reg = Sigma_tilde + jitter_eye
            # X = Sigma_reg^{-1} @ Sigma_star, solve via: Sigma_reg @ X = Sigma_star
            X = torch.linalg.solve(Sigma_reg, Sigma_star)
            trace_term = torch.trace(X)
            logdet_term = self._safe_logdet_spd(X, jitter=self.stein_jitter)
            l_shape_val = (trace_term - logdet_term - N) / N
            l_shape_val = torch.clamp(l_shape_val, min=0.0)
            alpha_hat = torch.tensor(0.0, device=device, dtype=dtype)
        elif self.loss_type == "normalized_mse":
            l_shape_val = self._normalized_mse_loss(log_eigs, target)
        elif self.loss_type == "wasserstein":
            # Build target eigenvalue distribution from power law.
            target_eigs = top_eigs[0].detach() * n.float() ** (-alpha_c.item())
            l_shape_val = self._wasserstein_loss(top_eigs, target_eigs, K)
        elif self.loss_type == "alpha_regression":
            l_shape_val, alpha_hat = self._alpha_regression_loss(top_eigs, alpha_c)
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type!r}")

        # ==================================================================
        # Step 5: Decorrelation loss (dual objective)
        # ==================================================================
        l_decor_val = torch.tensor(0.0, device=device, dtype=dtype)
        if self.use_dual_objective and B >= 2:
            l_decor_val = self._decorrelation_loss(H_bar, N)

        # ==================================================================
        # Step 6: Combined loss
        # ==================================================================
        loss = self.gamma_shape * l_shape_val
        if self.use_dual_objective:
            loss = loss + self.gamma_decor * l_decor_val

        # Also provide a v1-compatible l_spectral (unweighted, raw MSE).
        if self.loss_type in ("stein", "stein_diag", "stein_proj", "kl_eig", "gaussian_kl", "kl_eigvals", "stein_diagonal", "stein_full"):
            l_spectral_raw = l_shape_val.detach()
        else:
            l_spectral_raw = ((log_eigs - target) ** 2).mean()

        result = {
            "loss": loss,
            "l_shape": l_shape_val.detach(),
            "l_decor": l_decor_val.detach() if isinstance(l_decor_val, torch.Tensor) else torch.tensor(l_decor_val, device=device, dtype=dtype),
            "d_batch": d_batch,
            "d_ema": self.d_ema.detach().clone(),
            "alpha_c": alpha_c.detach() if isinstance(alpha_c, torch.Tensor) else torch.tensor(alpha_c, device=device, dtype=dtype),
            "alpha_hat": alpha_hat.detach() if isinstance(alpha_hat, torch.Tensor) else torch.tensor(alpha_hat, device=device, dtype=dtype),
            "l_spectral": l_spectral_raw.detach(),
            "eigenvalues": top_eigs.detach(),
        }

        # Add Stein diagnostics (always present, harmless for non-stein modes).
        result["stein_b_eff"] = torch.tensor(float(stein_b_eff), device=device, dtype=dtype)
        result["stein_warmup_frac"] = torch.tensor(stein_warmup_frac, device=device, dtype=dtype)

        # Stein-specific eigenvalue diagnostics from the per-batch spectrum.
        if self.loss_type == "stein":
            min_eig = eigenvalues[-1] if eigenvalues.numel() > 0 else torch.tensor(0.0, device=device, dtype=dtype)
            max_eig = eigenvalues[0] if eigenvalues.numel() > 0 else torch.tensor(1.0, device=device, dtype=dtype)
            result["stein_min_eig"] = min_eig
            result["stein_cond"] = max_eig / (min_eig + self.eps)

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _zero_result(
        self, zero: torch.Tensor, N: int, device: torch.device, dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Return a zero-valued result dict for edge cases."""
        return {
            "loss": zero,
            "l_shape": zero,
            "l_decor": zero,
            "d_batch": zero,
            "d_ema": self.d_ema.clone(),
            "alpha_c": zero,
            "alpha_hat": zero,
            "l_spectral": zero,
            "eigenvalues": torch.zeros(min(N, self.top_k), device=device, dtype=dtype),
        }


class MultiLayerDCSRv2Loss(nn.Module):
    """Improvement 4: Multi-layer spectral regularization.

    Wraps DCSRv2Loss to apply it across multiple transformer blocks
    with per-layer weights.

    Args:
        feature_dim: Feature dimension for each layer.
        num_layers: Number of layers to regularize.
        layer_weights: Per-layer weight multipliers. If None, defaults to
            uniform weights (1.0 for each layer).
        **kwargs: Forwarded to DCSRv2Loss constructor.
    """

    def __init__(
        self,
        feature_dim: int,
        num_layers: int = 1,
        layer_weights: list[float] | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.layer_weights = layer_weights or [1.0] * num_layers

        self.losses = nn.ModuleList([
            DCSRv2Loss(feature_dim=feature_dim, **kwargs)
            for _ in range(num_layers)
        ])

    def forward(
        self, hidden_states: list[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Apply DCSRv2Loss to each layer and aggregate.

        Args:
            hidden_states: List of (B, N) tensors, one per layer.

        Returns:
            Aggregated result dict with summed loss and per-layer details.
        """
        assert len(hidden_states) == self.num_layers, (
            f"Expected {self.num_layers} hidden states, got {len(hidden_states)}"
        )

        total_loss = torch.tensor(0.0, device=hidden_states[0].device, dtype=hidden_states[0].dtype)
        per_layer: list[dict[str, torch.Tensor]] = []

        for i, (loss_fn, H) in enumerate(zip(self.losses, hidden_states)):
            result = loss_fn(H)
            total_loss = total_loss + self.layer_weights[i] * result["loss"]
            per_layer.append(result)

        # Return the last layer's diagnostics plus the aggregated loss.
        out = per_layer[-1].copy()
        out["loss"] = total_loss
        out["per_layer"] = per_layer  # type: ignore[assignment]
        return out
