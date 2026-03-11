"""Label-Distribution-Aware Margin (LDAM) Loss with Deferred Re-Weighting (DRW).

LDAM enforces class-dependent margins in the cross-entropy loss, where minority
classes get larger margins to encourage better separation.

DRW (Deferred Re-Weighting) applies class-balanced loss weights only after a
specified warmup epoch, allowing the model to learn reasonable features first
before enforcing class balance.

Reference:
    Cao et al. (2019), "Learning Imbalanced Datasets with Label-Distribution-
    Aware Margin Loss", NeurIPS 2019.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LDAMLoss(nn.Module):
    """LDAM loss with optional Deferred Re-Weighting (DRW).

    Args:
        cls_num_list: List of per-class sample counts (length = num_classes).
        max_m: Maximum margin constant C. Margins per class are
            C / n_j^(1/4) where n_j is the class count.
        s: Scaling factor applied to logits (default 30).
        drw_start_epoch: Epoch at which DRW re-weighting kicks in.
            Before this epoch, all classes have equal weight (1.0).
            If 0, DRW is always active.
    """

    def __init__(
        self,
        cls_num_list: list[int],
        max_m: float = 0.5,
        s: float = 30.0,
        drw_start_epoch: int = 0,
    ) -> None:
        super().__init__()
        self.s = s
        self.drw_start_epoch = drw_start_epoch

        # Per-class margins: C / n_j^{1/4}.
        cls_num = np.array(cls_num_list, dtype=np.float32)
        margins = max_m / np.power(cls_num, 0.25)
        self.register_buffer("margins", torch.tensor(margins, dtype=torch.float32))

        # Per-class DRW weights: effective number weighting = (1-beta)/(1-beta^n).
        # Common choice: beta = (N-1)/N where N = total samples.
        beta = 0.9999
        effective_num = 1.0 - np.power(beta, cls_num)
        weights = (1.0 - beta) / (effective_num + 1e-8)
        weights = weights / weights.sum() * len(cls_num_list)
        self.register_buffer("drw_weights", torch.tensor(weights, dtype=torch.float32))

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        epoch: int = 0,
    ) -> torch.Tensor:
        """Compute LDAM loss with optional DRW.

        Args:
            logits: Raw model outputs, shape (B, C).
            targets: Ground-truth class indices, shape (B,).
            epoch: Current training epoch (1-based) for DRW scheduling.

        Returns:
            Scalar loss tensor.
        """
        # Gather per-sample margins based on target class.
        batch_margins = self.margins[targets]  # (B,)

        # Subtract margin from the logit of the correct class.
        # logit_j - margin_j for the target class, leave others unchanged.
        one_hot = F.one_hot(targets, num_classes=logits.size(1)).float()
        adjusted_logits = logits - one_hot * batch_margins.unsqueeze(1)

        # Scale logits.
        adjusted_logits = adjusted_logits * self.s

        # DRW weighting: apply class-balanced weights after drw_start_epoch.
        if epoch >= self.drw_start_epoch and self.drw_start_epoch >= 0:
            weight = self.drw_weights
        else:
            weight = None

        return F.cross_entropy(adjusted_logits, targets, weight=weight)
