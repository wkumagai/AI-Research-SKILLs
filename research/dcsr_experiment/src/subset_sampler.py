"""Low-data subset creation utilities.

Provides stratified subset sampling for CIFAR-100 and similar classification
datasets, maintaining class balance even at very low fractions (e.g., 5%).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

import numpy as np
from torch.utils.data import Dataset, Subset


def create_stratified_subset(
    dataset: Dataset,
    fraction: float,
    seed: int = 42,
) -> Subset:
    """Create a stratified subset maintaining class balance.

    Selects ``fraction`` of each class's samples so that the resulting
    subset preserves the original label distribution.

    Args:
        dataset: A classification dataset with a ``targets`` attribute
            (e.g., ``torchvision.datasets.CIFAR100``).  Falls back to
            iterating ``dataset.targets`` if it is a list, or accesses
            ``dataset[i][1]`` otherwise.
        fraction: Float in (0, 1], e.g. 0.05 for 5%.
        seed: Random seed for reproducibility.

    Returns:
        A ``torch.utils.data.Subset`` of the original dataset with
        balanced classes.

    Raises:
        ValueError: If fraction is not in (0, 1].
    """
    if not (0.0 < fraction <= 1.0):
        raise ValueError(f"fraction must be in (0, 1], got {fraction}")

    # Gather per-class indices.
    targets = _get_targets(dataset)
    class_indices: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        class_indices[int(label)].append(idx)

    rng = np.random.RandomState(seed)
    selected_indices: list[int] = []

    for cls in sorted(class_indices.keys()):
        indices = class_indices[cls]
        n_select = max(1, int(len(indices) * fraction))  # at least 1 per class
        chosen = rng.choice(indices, size=n_select, replace=False)
        selected_indices.extend(chosen.tolist())

    # Sort for determinism (order within each class was random, but
    # the overall ordering should be stable for reproducibility).
    selected_indices.sort()

    return Subset(dataset, selected_indices)


def _get_targets(dataset: Dataset) -> Sequence[int]:
    """Extract target labels from a dataset.

    Supports datasets with a ``targets`` attribute (CIFAR, MNIST, etc.),
    ``labels`` attribute (STL-10), ``Subset`` wrappers (avoids loading
    every image just to read labels), and generic datasets accessible via
    ``dataset[i][1]``.
    """
    if hasattr(dataset, "targets"):
        return dataset.targets  # type: ignore[return-value]

    if hasattr(dataset, "labels") and dataset.labels is not None:
        return dataset.labels  # type: ignore[return-value]

    # Handle Subset: extract targets from the underlying dataset without
    # triggering expensive transforms on every item.
    if isinstance(dataset, Subset):
        underlying = _get_targets(dataset.dataset)
        return [underlying[i] for i in dataset.indices]

    # Fallback: iterate the dataset (slow but general).
    return [dataset[i][1] for i in range(len(dataset))]  # type: ignore[arg-type]
