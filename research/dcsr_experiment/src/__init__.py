"""DCSR experiment source package.

Dynamic Critical Spectral Regularization based on:
Tatsukawa & Teramae (2025), "The cortical critical power law balances
energy and information in an optimal fashion", PNAS.
"""

from .covreg_loss import CovRegLoss
from .dcsr_loss import DCSRLoss
from .dcsr_v2_loss import DCSRv2Loss, MultiLayerDCSRv2Loss
from .decov_loss import DeCovLoss
from .subset_sampler import create_stratified_subset

__all__ = [
    "CovRegLoss",
    "DCSRLoss",
    "DCSRv2Loss",
    "DeCovLoss",
    "MultiLayerDCSRv2Loss",
    "create_stratified_subset",
]
