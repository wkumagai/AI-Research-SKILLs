"""Spectral normalization utility for model layers.

Applies spectral normalization to all nn.Linear layers in a model,
optionally skipping the classification head. This constrains the
Lipschitz constant of linear transformations, improving training
stability and generalization.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.utils


def apply_spectral_norm(model: nn.Module, skip_head: bool = True) -> nn.Module:
    """Apply spectral normalization to all nn.Linear layers.

    Args:
        model: The model to modify (in-place).
        skip_head: If True, skip the classification head layer.

    Returns:
        The modified model (same object, for chaining).
    """
    # Identify the classifier module to skip (works for ViT "head",
    # ResNet "fc", ConvNeXt "head.fc", etc.).
    classifier = model.get_classifier() if skip_head and hasattr(model, "get_classifier") else None

    for _name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if classifier is not None and module is classifier:
            continue
        try:
            torch.nn.utils.spectral_norm(module)
        except Exception:
            # Some layers (e.g. already-wrapped or custom) may not support
            # spectral_norm; skip them silently.
            pass

    return model
