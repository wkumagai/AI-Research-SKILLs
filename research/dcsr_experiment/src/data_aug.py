"""Mixup and CutMix data augmentation utilities.

Provides batch-level augmentation functions that blend pairs of samples
to produce softer training targets, improving generalization and
calibration of deep classifiers.

References:
    - Zhang et al. (2018), "mixup: Beyond Empirical Risk Minimization"
    - Yun et al. (2019), "CutMix: Regularization Strategy to Train Strong
      Classifiers with Localizable Features"
"""

from __future__ import annotations

import numpy as np
import torch


def mixup_data(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply Mixup augmentation to a batch.

    Linearly interpolates pairs of images and returns both original label
    vectors so the loss can be computed as a convex combination.

    Args:
        images: Batch of images, shape (B, C, H, W).
        labels: Corresponding labels, shape (B,).
        alpha: Beta distribution parameter. Higher values produce more
            aggressive mixing. Set to 0 to disable (lam=1.0).

    Returns:
        A tuple (mixed_images, labels_a, labels_b, lam) where lam is
        the mixing coefficient applied to labels_a.
    """
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)

    mixed = lam * images + (1 - lam) * images[index]
    return mixed, labels, labels[index], lam


def cutmix_data(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Apply CutMix augmentation to a batch.

    Cuts a rectangular region from one image and pastes it onto another,
    adjusting the label mixing ratio to match the actual pasted area.

    Args:
        images: Batch of images, shape (B, C, H, W).
        labels: Corresponding labels, shape (B,).
        alpha: Beta distribution parameter. Higher values produce more
            variable cut sizes. Set to 0 to disable (lam=1.0).

    Returns:
        A tuple (mixed_images, labels_a, labels_b, lam) where lam is
        adjusted to reflect the actual area ratio after clipping.
    """
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    batch_size = images.size(0)
    index = torch.randperm(batch_size, device=images.device)

    _, _, H, W = images.shape

    # Compute random bounding box.
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # Random center.
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    # Clip to image bounds.
    x1 = max(0, cx - cut_w // 2)
    y1 = max(0, cy - cut_h // 2)
    x2 = min(W, cx + cut_w // 2)
    y2 = min(H, cy + cut_h // 2)

    # Paste region from shuffled images.
    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]

    # Adjust lam to actual area ratio.
    lam = 1.0 - (x2 - x1) * (y2 - y1) / (W * H)

    return mixed, labels, labels[index], lam
