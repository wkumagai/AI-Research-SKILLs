"""Sharpness-Aware Minimization (SAM) optimizer wrapper.

Implements the SAM two-step optimization procedure:
  1. Compute gradient of the loss at current weights.
  2. Perturb weights in the gradient direction (ascent step) by rho.
  3. Compute gradient at perturbed weights (the "sharp" gradient).
  4. Restore original weights and apply the sharp gradient (descent step).

Reference:
    Foret et al. (2021), "Sharpness-Aware Minimization for Efficiently
    Improving Generalization", ICLR 2021.
"""

from __future__ import annotations

import torch


class SAM(torch.optim.Optimizer):
    """SAM wrapper around any base optimizer.

    Args:
        params: Model parameters (or param groups).
        base_optimizer_cls: The base optimizer class (e.g., torch.optim.AdamW).
        rho: Neighborhood size for the perturbation. Default 0.05.
        **kwargs: Keyword arguments forwarded to the base optimizer constructor.
    """

    def __init__(
        self,
        params,
        base_optimizer_cls: type[torch.optim.Optimizer],
        rho: float = 0.05,
        **kwargs,
    ) -> None:
        assert rho >= 0.0, f"rho must be non-negative, got {rho}"
        defaults = dict(rho=rho)
        super().__init__(params, defaults)
        # Build the base optimizer with the same param groups.
        self.base_optimizer = base_optimizer_cls(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self) -> None:
        """Ascent step: perturb weights by rho * grad / ||grad||."""
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                # Store original weights.
                self.state[p]["old_p"] = p.data.clone()
                # Epsilon perturbation.
                e_w = p.grad * scale
                p.add_(e_w)

    @torch.no_grad()
    def second_step(self) -> None:
        """Descent step: restore original weights, then apply base optimizer."""
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                # Restore original parameters.
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()

    @torch.no_grad()
    def step(self, closure=None) -> None:
        """Standard step (not used in SAM two-step mode).

        For SAM, call first_step() and second_step() explicitly.
        This fallback just delegates to the base optimizer.
        """
        self.base_optimizer.step(closure)

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.base_optimizer.zero_grad(set_to_none=set_to_none)

    def _grad_norm(self) -> torch.Tensor:
        """Compute the L2 norm of all gradients across all param groups."""
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2,
        )
        return norm
