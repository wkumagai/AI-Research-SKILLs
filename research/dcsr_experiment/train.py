"""Training script for ViT on CIFAR-100 with optional DCSR regularization.

Compares baseline (CrossEntropy only) vs DCSR-regularized training using a
Vision Transformer from timm. Logs metrics to TensorBoard and optionally to
Weights & Biases if configured via environment variables.

Usage:
    # Baseline run
    python train.py --output_dir ./outputs/baseline

    # DCSR run
    python train.py --use_dcsr --output_dir ./outputs/dcsr

    # Quick smoke test
    python train.py --epochs 1 --output_dir ./outputs/smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for server/CI environments.
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm

import yaml
import timm
from sklearn.metrics import f1_score

# ---------------------------------------------------------------------------
# Ensure the src package is importable when running from dcsr_experiment/.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from src.dcsr_loss import DCSRLoss
from src.dcsr_v2_loss import DCSRv2Loss


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class Config:
    """All hyperparameters and paths for a single training run."""

    # Data
    dataset: str = "cifar100"
    data_dir: str = "./data"
    num_workers: int = 4

    # Model
    model_name: str = "vit_tiny_patch16_224"
    num_classes: int = 100

    # Training
    epochs: int = 30
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-4

    # DCSR
    use_dcsr: bool = False
    dcsr_gamma: float = 0.1
    dcsr_top_k: int = 128
    dcsr_ema_beta: float = 0.99
    dcsr_warmup_epochs: int = 0  # linearly ramp gamma from 0 over this many epochs

    # DCSR v2
    use_dcsr_v2: bool = False
    dcsr_v2_gamma_shape: float = 0.1
    dcsr_v2_gamma_decor: float = 0.05
    dcsr_v2_loss_type: str = "normalized_mse"  # 'normalized_mse', 'wasserstein', 'alpha_regression', 'stein', 'stein_diag', 'stein_proj', 'kl_eig', 'gaussian_kl'
    dcsr_v2_use_dual: bool = True
    dcsr_v2_dim_buffer: int = 4
    dcsr_v2_alpha_warmup: int = 1000

    # DCSR v2 Stein covariance buffer
    dcsr_v2_stein_covbuf_batches: int = 0   # 0=disabled; >0 accumulates N prior batches for full-rank cov
    dcsr_v2_stein_gamma_warmup_steps: int = 0  # steps to linearly warm up gamma from 0
    dcsr_v2_stein_target_tail_k: int = 0    # 0=no tail flatten; >0 flatten target beyond this rank
    dcsr_v2_stein_target_mix_rho: float = 1.0  # 1.0=pure power-law target; <1 mixes with I/N
    dcsr_v2_stein_jitter: float = 1e-5      # jitter for covariance regularization
    dcsr_v2_stein_proj_dim: int = 64       # projection dimension for stein_proj mode

    # Low-data regime
    data_fraction: float = 1.0
    val_split: float = 0.1  # fraction of train set to hold out as validation

    # Long-tail imbalance (EXP-2)
    imbalance_factor: int = 0  # 0 = balanced; >0 = exponential class imbalance ratio

    # Baseline regularization methods
    use_label_smoothing: bool = False
    label_smoothing: float = 0.1
    drop_path_rate: float = 0.0
    use_spectral_norm: bool = False
    use_decov: bool = False
    decov_gamma: float = 0.05
    use_covreg: bool = False
    covreg_gamma: float = 0.04
    use_vcreg: bool = False
    vcreg_gamma_var: float = 0.05
    vcreg_gamma_cov: float = 0.05
    use_mixup: bool = False
    mixup_alpha: float = 0.2
    use_cutmix: bool = False
    cutmix_alpha: float = 1.0

    # RandAugment
    use_randaugment: bool = False
    randaugment_n: int = 2
    randaugment_m: int = 9

    # SAM optimizer
    use_sam: bool = False
    sam_rho: float = 0.05

    # DCSR v2 alpha modes
    dcsr_v2_alpha_mode: str = "dynamic"  # "dynamic", "fixed", "shuffled", "random"
    dcsr_v2_fixed_alpha: float = 1.5
    dcsr_v2_alpha_range_lo: float = 1.0
    dcsr_v2_alpha_range_hi: float = 2.5

    # DCSR v2 target spectrum shape
    dcsr_v2_target_shape: str = "power_law"  # "power_law", "flat", "exponential", "random_monotone"

    # DCSR v2 numerical stability
    dcsr_v2_eps: float = 1e-8  # Numerical stability epsilon for shape loss

    # Covariance shrinkage
    cov_shrinkage: str = "none"  # none, ridge, ledoit_wolf
    cov_shrinkage_eps: float = 1e-3  # ridge epsilon

    # Long-tail loss methods
    use_ldam_drw: bool = False
    ldam_max_m: float = 0.5
    ldam_s: float = 30.0
    use_balanced_softmax: bool = False
    use_logit_adjustment: bool = False
    logit_adj_tau: float = 1.0

    # cRT (Classifier Re-Training)
    use_crt: bool = False
    crt_epochs: int = 10

    # Logging
    output_dir: str = "./outputs"
    log_interval: int = 50  # batches
    log_grad_norm: bool = False
    log_condition_number: bool = False
    seed: int = 42


def config_from_args() -> Config:
    """Build a Config from command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Train ViT on CIFAR-100 with optional DCSR regularization."
    )
    cfg = Config()
    for name, default in vars(cfg).items():
        arg_type = type(default)
        if arg_type is bool:
            if not default:
                # Default False: --flag enables it
                parser.add_argument(
                    f"--{name}",
                    action="store_true",
                    default=default,
                )
            else:
                # Default True: --no_flag disables it
                parser.add_argument(
                    f"--no_{name}",
                    dest=name,
                    action="store_false",
                    default=default,
                )
        else:
            parser.add_argument(f"--{name}", type=arg_type, default=default)
    args = parser.parse_args()
    return Config(**vars(args))


# ============================================================================
# Data
# ============================================================================

DATASET_CONFIGS = {
    "cifar100": {
        "num_classes": 100,
        "mean": (0.5071, 0.4867, 0.4408),
        "std": (0.2675, 0.2565, 0.2761),
        "make_train": lambda r, t, d: datasets.CIFAR100(root=r, train=True, download=d, transform=t),
        "make_val": lambda r, t, d: datasets.CIFAR100(root=r, train=False, download=d, transform=t),
    },
    "cifar10": {
        "num_classes": 10,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "make_train": lambda r, t, d: datasets.CIFAR10(root=r, train=True, download=d, transform=t),
        "make_val": lambda r, t, d: datasets.CIFAR10(root=r, train=False, download=d, transform=t),
    },
    "stl10": {
        "num_classes": 10,
        "mean": (0.4467, 0.4398, 0.4066),
        "std": (0.2603, 0.2566, 0.2713),
        "make_train": lambda r, t, d: datasets.STL10(root=r, split="train", download=d, transform=t),
        "make_val": lambda r, t, d: datasets.STL10(root=r, split="test", download=d, transform=t),
    },
}


def _stratified_train_val_split(
    dataset: Dataset,
    val_fraction: float,
    seed: int,
) -> tuple[Subset, Subset]:
    """Split a classification dataset into train/val with stratified sampling.

    Returns (train_subset, val_subset) where *val_fraction* of each class
    is assigned to the validation portion.
    """
    from collections import defaultdict
    from src.subset_sampler import _get_targets

    targets = _get_targets(dataset)
    class_indices: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        class_indices[int(label)].append(idx)

    rng = np.random.RandomState(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []

    for cls in sorted(class_indices.keys()):
        indices = np.array(class_indices[cls])
        rng.shuffle(indices)
        n_val = max(1, int(len(indices) * val_fraction))
        val_indices.extend(indices[:n_val].tolist())
        train_indices.extend(indices[n_val:].tolist())

    train_indices.sort()
    val_indices.sort()
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def _make_longtail_indices(
    targets: list[int],
    num_classes: int,
    imbalance_factor: int,
    seed: int,
) -> tuple[list[int], dict[int, int]]:
    """Create long-tail (exponentially imbalanced) class distribution indices.

    For each class *i* (sorted by class index), the number of retained samples
    is::

        n_i = n_max * (1 / imbalance_factor) ** (i / (num_classes - 1))

    where *n_max* is the per-class count in the original (balanced) dataset.

    Args:
        targets: Per-sample class labels (indices into the dataset).
        num_classes: Total number of classes.
        imbalance_factor: Ratio between the largest and smallest class.
            Must be >= 1.
        seed: Random seed for reproducible subsampling.

    Returns:
        (selected_indices, class_counts) where *class_counts* maps each class
        id to the number of training samples retained for that class.
    """
    from collections import defaultdict

    class_indices: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        class_indices[int(label)].append(idx)

    rng = np.random.RandomState(seed)
    selected_indices: list[int] = []
    class_counts: dict[int, int] = {}

    for cls in range(num_classes):
        indices = np.array(class_indices[cls])
        n_max = len(indices)  # original per-class count
        # Exponential decay: class 0 keeps n_max, class (C-1) keeps n_max / imbalance_factor.
        if num_classes > 1:
            n_i = max(1, int(n_max * (1.0 / imbalance_factor) ** (cls / (num_classes - 1))))
        else:
            n_i = n_max
        rng.shuffle(indices)
        chosen = indices[:n_i]
        selected_indices.extend(chosen.tolist())
        class_counts[cls] = n_i

    selected_indices.sort()
    return selected_indices, class_counts


def build_dataloaders(
    cfg: Config,
) -> tuple[DataLoader, DataLoader, DataLoader | None, dict[int, int] | None]:
    """Return (train_loader, val_loader, test_loader, lt_class_counts).

    When ``cfg.val_split > 0``, the original training set is split into train
    and val portions (stratified), and the original test set is returned as
    *test_loader*.  When ``val_split == 0``, behaviour matches the original:
    the original test set is used as *val_loader* and *test_loader* is None.

    *lt_class_counts* is non-None only when ``imbalance_factor > 0``; it maps
    each class id to the number of training samples after long-tail sampling.
    """
    # Mutual exclusivity: data_fraction and imbalance_factor cannot both be active.
    if cfg.data_fraction < 1.0 and cfg.imbalance_factor > 0:
        raise ValueError(
            "data_fraction and imbalance_factor are mutually exclusive. "
            f"Got data_fraction={cfg.data_fraction}, imbalance_factor={cfg.imbalance_factor}"
        )

    ds_cfg = DATASET_CONFIGS[cfg.dataset]
    mean, std = ds_cfg["mean"], ds_cfg["std"]

    train_transform_list = [
        transforms.Resize(224),
        transforms.RandomCrop(224, padding=4),
        transforms.RandomHorizontalFlip(),
    ]
    if cfg.use_randaugment:
        train_transform_list.append(
            transforms.RandAugment(num_ops=cfg.randaugment_n, magnitude=cfg.randaugment_m)
        )
    train_transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_transform = transforms.Compose(train_transform_list)
    val_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    full_train_dataset = ds_cfg["make_train"](cfg.data_dir, train_transform, True)
    test_dataset = ds_cfg["make_val"](cfg.data_dir, val_transform, True)

    test_loader: DataLoader | None = None
    lt_class_counts: dict[int, int] | None = None

    if cfg.val_split > 0:
        # For val split we need the train data with *val* transforms as well.
        full_train_dataset_val_tfm = ds_cfg["make_train"](cfg.data_dir, val_transform, False)

        train_subset, val_subset_indices_only = _stratified_train_val_split(
            full_train_dataset, cfg.val_split, seed=cfg.seed,
        )
        # val_subset should use val_transform, so rebuild from the val-transform copy.
        val_subset = Subset(full_train_dataset_val_tfm, val_subset_indices_only.indices)

        train_dataset: Dataset = train_subset

        # Low-data regime: subsample the train portion (after the split).
        if cfg.data_fraction < 1.0:
            from src.subset_sampler import create_stratified_subset
            train_dataset = create_stratified_subset(train_dataset, cfg.data_fraction, seed=cfg.seed)

        # Long-tail imbalance: subsample the train portion with exponential decay.
        if cfg.imbalance_factor > 0:
            from src.subset_sampler import _get_targets
            targets = list(_get_targets(train_dataset))
            lt_indices, lt_class_counts = _make_longtail_indices(
                targets, cfg.num_classes, cfg.imbalance_factor, seed=cfg.seed,
            )
            train_dataset = Subset(train_dataset, lt_indices)

        val_dataset: Dataset = val_subset

        pin = torch.cuda.is_available()
        test_loader = DataLoader(
            test_dataset,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            persistent_workers=cfg.num_workers > 0,
        )
    else:
        # Original behaviour: test set is used as val set.
        train_dataset = full_train_dataset
        val_dataset = test_dataset

        # Low-data regime: create a stratified subset.
        if cfg.data_fraction < 1.0:
            from src.subset_sampler import create_stratified_subset
            train_dataset = create_stratified_subset(train_dataset, cfg.data_fraction, seed=cfg.seed)

        # Long-tail imbalance (no val_split path).
        if cfg.imbalance_factor > 0:
            from src.subset_sampler import _get_targets
            targets = list(_get_targets(train_dataset))
            lt_indices, lt_class_counts = _make_longtail_indices(
                targets, cfg.num_classes, cfg.imbalance_factor, seed=cfg.seed,
            )
            train_dataset = Subset(train_dataset, lt_indices)

    pin = torch.cuda.is_available()  # pin_memory only for CUDA
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=True,
        persistent_workers=cfg.num_workers > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        persistent_workers=cfg.num_workers > 0,
    )
    return train_loader, val_loader, test_loader, lt_class_counts


# ============================================================================
# Model and hook
# ============================================================================

def build_model(cfg: Config, device: torch.device) -> nn.Module:
    """Create a timm model for the configured dataset."""
    model = timm.create_model(
        cfg.model_name, pretrained=False, num_classes=cfg.num_classes,
        drop_path_rate=cfg.drop_path_rate,
    )
    if cfg.use_spectral_norm:
        from src.spectral_norm import apply_spectral_norm
        model = apply_spectral_norm(model)
    model = model.to(device)
    return model


def register_feature_capture(model: nn.Module) -> dict[str, torch.Tensor]:
    """Capture pre-logits features from any timm model.

    For ViT-style models (with ``blocks``), hooks the last transformer block
    to capture the CLS token before the final LayerNorm — matching the
    original feature point used for DCSR tuning.

    For CNN-style models (ResNet, ConvNeXt, etc.), uses a pre-hook on the
    classifier head to capture pooled features before the final linear layer.

    Returns the mutable dict that stores captured features.
    """
    features: dict[str, torch.Tensor] = {}

    # ViT-style: hook last transformer block (pre-LayerNorm CLS token).
    if hasattr(model, "blocks") and len(model.blocks) > 0:
        def vit_hook(_module: nn.Module, _input: tuple, output: torch.Tensor) -> None:
            if output.dim() == 3:
                features["hidden"] = output[:, 0, :]  # CLS token
            else:
                features["hidden"] = output
        model.blocks[-1].register_forward_hook(vit_hook)
        return features

    # CNN-style: pre-hook on classifier captures pooled pre-logits features.
    classifier = model.get_classifier()

    def classifier_pre_hook(_module: nn.Module, input: tuple) -> None:
        features["hidden"] = input[0]  # (B, D)

    classifier.register_forward_pre_hook(classifier_pre_hook)
    return features


# ============================================================================
# Visualization
# ============================================================================

def plot_eigenvalue_spectrum(
    eigenvalues: torch.Tensor,
    alpha_c: float,
    epoch: int,
    output_dir: str,
) -> str:
    """Log-log plot of eigenvalue spectrum with the target critical slope.

    Returns the path to the saved figure.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    K = len(eigenvalues)
    n = np.arange(1, K + 1)

    # Actual spectrum.
    ax.loglog(n, eigenvalues.cpu().numpy(), "b.-", label="Actual spectrum")

    # Target: lambda_1 * n^{-alpha_c}.
    target = eigenvalues[0].item() * n ** (-alpha_c)
    ax.loglog(n, target, "r--", label=f"Target slope -alpha_c={-alpha_c:.3f}")

    ax.set_xlabel("Rank n")
    ax.set_ylabel("Eigenvalue lambda_n")
    ax.set_title(f"Eigenvalue Spectrum (Epoch {epoch})")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(output_dir, f"spectrum_epoch_{epoch:03d}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================================
# Training
# ============================================================================

def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    features: dict[str, torch.Tensor],
    dcsr_loss_fn: DCSRLoss | None,
    cfg: Config,
    epoch: int,
    writer: SummaryWriter,
    global_step: int,
    decov_loss_fn: nn.Module | None = None,
    covreg_loss_fn: nn.Module | None = None,
    vcreg_loss_fn: nn.Module | None = None,
    dcsr_v2_loss_fn: DCSRv2Loss | None = None,
    ldam_loss_fn: nn.Module | None = None,
    balanced_softmax_loss_fn: nn.Module | None = None,
    logit_adj_loss_fn: nn.Module | None = None,
) -> tuple[float, float, int, dict]:
    """Train for one epoch. Returns (avg_loss, accuracy, updated_global_step, extra).

    The *extra* dict contains:
        - ``"grad_norms"``: list[float] of per-step gradient norms (empty if not logging).
        - ``"nan_count"``: int count of NaN losses encountered (skipped).
        - ``"condition_numbers"``: list[float] of per-step condition numbers (empty if not logging).
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    nan_count = 0
    grad_norms: list[float] = []
    condition_numbers: list[float] = []

    ls = cfg.label_smoothing if cfg.use_label_smoothing else 0.0

    pbar = tqdm(train_loader, desc=f"Epoch {epoch} [train]", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        # Mixup / CutMix augmentation (applied before forward pass).
        mixed = False
        labels_a = labels
        labels_b = labels
        lam = 1.0
        if cfg.use_mixup or cfg.use_cutmix:
            from src.data_aug import mixup_data, cutmix_data
            if cfg.use_mixup and cfg.use_cutmix:
                # When both are enabled, randomly choose one per batch (50/50).
                if np.random.rand() < 0.5:
                    images, labels_a, labels_b, lam = cutmix_data(images, labels, cfg.cutmix_alpha)
                else:
                    images, labels_a, labels_b, lam = mixup_data(images, labels, cfg.mixup_alpha)
            elif cfg.use_cutmix:
                images, labels_a, labels_b, lam = cutmix_data(images, labels, cfg.cutmix_alpha)
            else:
                images, labels_a, labels_b, lam = mixup_data(images, labels, cfg.mixup_alpha)
            mixed = True

        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            logits = model(images)

            # Task loss (with optional label smoothing and mix handling).
            # Select alternative loss function for long-tail methods.
            if ldam_loss_fn is not None:
                if mixed:
                    task_loss = lam * ldam_loss_fn(logits, labels_a, epoch=epoch) + \
                                (1 - lam) * ldam_loss_fn(logits, labels_b, epoch=epoch)
                else:
                    task_loss = ldam_loss_fn(logits, labels, epoch=epoch)
            elif balanced_softmax_loss_fn is not None:
                if mixed:
                    task_loss = lam * balanced_softmax_loss_fn(logits, labels_a) + \
                                (1 - lam) * balanced_softmax_loss_fn(logits, labels_b)
                else:
                    task_loss = balanced_softmax_loss_fn(logits, labels)
            elif logit_adj_loss_fn is not None:
                if mixed:
                    task_loss = lam * logit_adj_loss_fn(logits, labels_a) + \
                                (1 - lam) * logit_adj_loss_fn(logits, labels_b)
                else:
                    task_loss = logit_adj_loss_fn(logits, labels)
            elif mixed:
                task_loss = lam * F.cross_entropy(logits, labels_a, label_smoothing=ls) + \
                            (1 - lam) * F.cross_entropy(logits, labels_b, label_smoothing=ls)
            else:
                task_loss = F.cross_entropy(logits, labels, label_smoothing=ls)

            total_loss = task_loss
            dcsr_info = None
            warmup_scale = 1.0

            if cfg.use_dcsr and dcsr_loss_fn is not None and "hidden" in features:
                # Apply warmup scaling to gamma.
                if cfg.dcsr_warmup_epochs > 0:
                    warmup_scale = min(1.0, epoch / cfg.dcsr_warmup_epochs)
                dcsr_info = dcsr_loss_fn(features["hidden"])
                total_loss = task_loss + warmup_scale * dcsr_info["loss"]

            # DeCov regularization.
            decov_info = None
            if cfg.use_decov and decov_loss_fn is not None and "hidden" in features:
                decov_info = decov_loss_fn(features["hidden"])
                total_loss = total_loss + decov_info["loss"]

            # CovReg regularization.
            covreg_info = None
            if cfg.use_covreg and covreg_loss_fn is not None and "hidden" in features:
                covreg_info = covreg_loss_fn(features["hidden"])
                total_loss = total_loss + covreg_info["loss"]

            # VCReg regularization.
            vcreg_info = None
            if cfg.use_vcreg and vcreg_loss_fn is not None and "hidden" in features:
                vcreg_info = vcreg_loss_fn(features["hidden"])
                total_loss = total_loss + vcreg_info["loss"]

            # DCSR v2 regularization.
            dcsr_v2_info = None
            if cfg.use_dcsr_v2 and dcsr_v2_loss_fn is not None and "hidden" in features:
                dcsr_v2_info = dcsr_v2_loss_fn(features["hidden"])
                total_loss = total_loss + dcsr_v2_info["loss"]

        # Skip NaN losses entirely (no backward, no optimizer step).
        if torch.isnan(total_loss):
            nan_count += 1
            continue

        optimizer.zero_grad()
        total_loss.backward()

        # Gradient norm logging (before optimizer step modifies gradients).
        if cfg.log_grad_norm and batch_idx % cfg.log_interval == 0:
            total_grad_norm = torch.norm(
                torch.stack([
                    p.grad.norm(p=2)
                    for p in model.parameters()
                    if p.grad is not None
                ]),
                p=2,
            )
            writer.add_scalar("train/grad_norm", total_grad_norm.item(), global_step)
            grad_norms.append(total_grad_norm.item())

        # SAM two-step optimization.
        if cfg.use_sam:
            optimizer.first_step()
            # Second forward pass at perturbed weights.
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
                logits_2 = model(images)
                if mixed:
                    task_loss_2 = lam * F.cross_entropy(logits_2, labels_a, label_smoothing=ls) + \
                                  (1 - lam) * F.cross_entropy(logits_2, labels_b, label_smoothing=ls)
                else:
                    task_loss_2 = F.cross_entropy(logits_2, labels, label_smoothing=ls)
                total_loss_2 = task_loss_2
                # Re-compute regularization losses at perturbed weights.
                if cfg.use_dcsr and dcsr_loss_fn is not None and "hidden" in features:
                    dcsr_info_2 = dcsr_loss_fn(features["hidden"])
                    total_loss_2 = total_loss_2 + warmup_scale * dcsr_info_2["loss"]
                if cfg.use_dcsr_v2 and dcsr_v2_loss_fn is not None and "hidden" in features:
                    dcsr_v2_info_2 = dcsr_v2_loss_fn(features["hidden"])
                    total_loss_2 = total_loss_2 + dcsr_v2_info_2["loss"]
            optimizer.zero_grad()
            total_loss_2.backward()
            optimizer.second_step()
        else:
            optimizer.step()

        # Accumulate metrics.
        running_loss += total_loss.item() * images.size(0)
        if mixed:
            _, predicted = logits.max(dim=1)
            correct += predicted.eq(labels_a).sum().item()
        else:
            _, predicted = logits.max(dim=1)
            correct += predicted.eq(labels).sum().item()
        total += labels.size(0)
        global_step += 1

        # Per-batch logging.
        if batch_idx % cfg.log_interval == 0:
            writer.add_scalar("train/batch_loss", total_loss.item(), global_step)
            if dcsr_info is not None:
                writer.add_scalar("dcsr/d_batch", dcsr_info["d_batch"].item(), global_step)
                writer.add_scalar("dcsr/d_ema", dcsr_info["d_ema"].item(), global_step)
                writer.add_scalar("dcsr/alpha_c", dcsr_info["alpha_c"].item(), global_step)
                writer.add_scalar("dcsr/l_spectral", dcsr_info["l_spectral"].item(), global_step)
                writer.add_scalar("dcsr/effective_gamma", cfg.dcsr_gamma * warmup_scale, global_step)
            if decov_info is not None:
                writer.add_scalar("decov/l_decov", decov_info["l_decov"].item(), global_step)
            if covreg_info is not None:
                writer.add_scalar("covreg/l_covreg", covreg_info["l_covreg"].item(), global_step)
            if vcreg_info is not None:
                writer.add_scalar("vcreg/l_var", vcreg_info["l_var"].item(), global_step)
                writer.add_scalar("vcreg/l_cov", vcreg_info["l_cov"].item(), global_step)
            if dcsr_v2_info is not None:
                writer.add_scalar("dcsr_v2/loss", dcsr_v2_info["loss"].item(), global_step)
                writer.add_scalar("dcsr_v2/l_shape", dcsr_v2_info["l_shape"].item(), global_step)
                writer.add_scalar("dcsr_v2/l_decor", dcsr_v2_info["l_decor"].item(), global_step)
                writer.add_scalar("dcsr_v2/d_batch", dcsr_v2_info["d_batch"].item(), global_step)
                writer.add_scalar("dcsr_v2/d_ema", dcsr_v2_info["d_ema"].item(), global_step)
                writer.add_scalar("dcsr_v2/alpha_c", dcsr_v2_info["alpha_c"].item(), global_step)
                if "stein_b_eff" in dcsr_v2_info:
                    writer.add_scalar("dcsr_v2/stein_b_eff", dcsr_v2_info["stein_b_eff"].item(), global_step)
                    writer.add_scalar("dcsr_v2/stein_warmup", dcsr_v2_info["stein_warmup_frac"].item(), global_step)
                if "stein_min_eig" in dcsr_v2_info:
                    writer.add_scalar("dcsr_v2/stein_min_eig", dcsr_v2_info["stein_min_eig"].item(), global_step)
                    writer.add_scalar("dcsr_v2/stein_cond", dcsr_v2_info["stein_cond"].item(), global_step)

            # Condition number logging from feature covariance.
            if cfg.log_condition_number and "hidden" in features:
                with torch.no_grad():
                    H_cond = features["hidden"]
                    H_cond_bar = H_cond - H_cond.mean(dim=0, keepdim=True)
                    cov_cond = (1.0 / (H_cond_bar.shape[0] - 1)) * H_cond_bar.T @ H_cond_bar
                    if cov_cond.device.type == "mps":
                        eigs_cond = torch.linalg.eigvalsh(cov_cond.cpu()).to(cov_cond.device)
                    else:
                        eigs_cond = torch.linalg.eigvalsh(cov_cond)
                    eigs_cond = eigs_cond.clamp(min=1e-12)
                    cond_num = eigs_cond[-1] / eigs_cond[0]
                    writer.add_scalar("train/condition_number", cond_num.item(), global_step)
                    condition_numbers.append(cond_num.item())

        pbar.set_postfix(loss=f"{total_loss.item():.4f}", acc=f"{100.0 * correct / total:.1f}%")

    avg_loss = running_loss / total if total > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    extra = {
        "grad_norms": grad_norms,
        "nan_count": nan_count,
        "condition_numbers": condition_numbers,
    }
    return avg_loss, accuracy, global_step, extra


@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> tuple[float, float, float]:
    """Evaluate the model on the validation set.

    Returns (avg_loss, accuracy, macro_f1).
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds: list[int] = []
    all_labels: list[int] = []

    for images, labels in tqdm(val_loader, desc="Validation", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = logits.max(dim=1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

        all_preds.extend(predicted.cpu().tolist())
        all_labels.extend(labels.cpu().tolist())

    avg_loss = running_loss / total
    accuracy = correct / total
    macro_f1 = f1_score(all_labels, all_preds, average="macro")
    return avg_loss, accuracy, macro_f1


@torch.no_grad()
def _evaluate_per_class(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int,
    lt_class_counts: dict[int, int],
) -> dict[str, object]:
    """Compute per-class accuracy and many/medium/few-shot breakdowns.

    Uses the training-set *lt_class_counts* to classify each class into:
        - many-shot:   > 100 training samples
        - medium-shot: 20 -- 100 training samples
        - few-shot:    < 20 training samples

    Returns a dict suitable for merging into metrics.json.
    """
    from collections import defaultdict

    model.eval()
    class_correct: dict[int, int] = defaultdict(int)
    class_total: dict[int, int] = defaultdict(int)

    for images, labels in tqdm(loader, desc="Per-class eval", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            logits = model(images)
        _, predicted = logits.max(dim=1)

        for pred, label in zip(predicted.cpu().tolist(), labels.cpu().tolist()):
            class_total[label] += 1
            if pred == label:
                class_correct[label] += 1

    # Per-class accuracy.
    per_class_acc: dict[str, float] = {}
    for cls in range(num_classes):
        if class_total[cls] > 0:
            per_class_acc[str(cls)] = class_correct[cls] / class_total[cls]
        else:
            per_class_acc[str(cls)] = 0.0

    # Split classes into many / medium / few shot based on training counts.
    many_correct, many_total = 0, 0
    medium_correct, medium_total = 0, 0
    few_correct, few_total = 0, 0

    for cls in range(num_classes):
        n_train = lt_class_counts.get(cls, 0)
        c = class_correct[cls]
        t = class_total[cls]

        if n_train > 100:
            many_correct += c
            many_total += t
        elif n_train >= 20:
            medium_correct += c
            medium_total += t
        else:
            few_correct += c
            few_total += t

    many_shot_acc = many_correct / many_total if many_total > 0 else 0.0
    medium_shot_acc = medium_correct / medium_total if medium_total > 0 else 0.0
    few_shot_acc = few_correct / few_total if few_total > 0 else 0.0

    # Balanced accuracy: mean of per-class accuracies.
    acc_values = [per_class_acc[str(c)] for c in range(num_classes) if class_total[c] > 0]
    balanced_acc = float(np.mean(acc_values)) if acc_values else 0.0

    return {
        "per_class_acc": per_class_acc,
        "many_shot_acc": many_shot_acc,
        "medium_shot_acc": medium_shot_acc,
        "few_shot_acc": few_shot_acc,
        "balanced_acc": balanced_acc,
        "lt_class_counts": {str(k): v for k, v in sorted(lt_class_counts.items())},
    }


# ============================================================================
# Main
# ============================================================================

def get_device() -> torch.device:
    """Select the best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def _save_spectrum(
    model: nn.Module,
    val_loader: DataLoader,
    features: dict[str, torch.Tensor],
    device: torch.device,
    cfg: Config,
) -> None:
    """Compute eigenvalue spectrum from val-set features and save as spectrum.npz.

    Keys saved: eigenvalues, effective_rank, offdiag_ratio, alpha_hat.
    """
    model.eval()
    all_feats: list[torch.Tensor] = []
    for images, _ in val_loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=(device.type == 'cuda')):
            _ = model(images)  # triggers feature hook
        if "hidden" in features:
            all_feats.append(features["hidden"].cpu())
    if not all_feats:
        return
    H = torch.cat(all_feats, dim=0).float()  # (N, D)
    # Centre features.
    H = H - H.mean(dim=0, keepdim=True)
    N = H.size(0)
    cov = (H.T @ H) / (N - 1)

    eigvals = torch.linalg.eigvalsh(cov)
    eigvals = eigvals.flip(0)  # descending
    eigvals = eigvals.clamp(min=0)

    # Effective rank: exp(entropy of normalised eigenvalues).
    p = eigvals / eigvals.sum().clamp(min=1e-12)
    p = p.clamp(min=1e-12)
    effective_rank = float(torch.exp(-torch.sum(p * torch.log(p))).item())

    # Off-diagonal ratio: ||C - diag(C)||_F / ||C||_F.
    diag_c = torch.diag(torch.diag(cov))
    offdiag_ratio = float(torch.norm(cov - diag_c).item() / torch.norm(cov).clamp(min=1e-12).item())

    # alpha_hat: best-fit power-law exponent via log-log regression.
    K = len(eigvals)
    if K > 1:
        log_n = torch.log(torch.arange(1, K + 1, dtype=torch.float32))
        log_eig = torch.log(eigvals.clamp(min=1e-30))
        # Simple linear regression: log_eig = -alpha * log_n + const
        A = torch.stack([log_n, torch.ones(K)], dim=1)
        sol = torch.linalg.lstsq(A, log_eig).solution
        alpha_hat = float(-sol[0].item())
    else:
        alpha_hat = 0.0

    np.savez(
        os.path.join(cfg.output_dir, "spectrum.npz"),
        eigenvalues=eigvals.numpy(),
        effective_rank=np.array(effective_rank),
        offdiag_ratio=np.array(offdiag_ratio),
        alpha_hat=np.array(alpha_hat),
    )
    print(
        f"Spectrum saved: effective_rank={effective_rank:.2f}, "
        f"offdiag_ratio={offdiag_ratio:.4f}, alpha_hat={alpha_hat:.4f}"
    )


def train(cfg: Config) -> dict[str, float]:
    """Full training loop. Returns a dict of final metrics."""
    # Reproducibility.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = get_device()
    print(f"Device: {device}")
    print(f"Model:  {cfg.model_name}")

    # Auto-set num_classes from dataset config.
    cfg.num_classes = DATASET_CONFIGS[cfg.dataset]["num_classes"]
    print(f"Dataset: {cfg.dataset} ({cfg.num_classes} classes)")

    print(f"DCSR: {'enabled' if cfg.use_dcsr else 'disabled'}")
    print(f"DCSR v2: {'enabled' if cfg.use_dcsr_v2 else 'disabled'}")
    if cfg.data_fraction < 1.0:
        print(f"Data fraction: {cfg.data_fraction:.1%}")
    if cfg.imbalance_factor > 0:
        print(f"Imbalance factor: {cfg.imbalance_factor}")

    # Directories.
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Save config snapshot for reproducibility.
    config_dict = {k: v for k, v in vars(cfg).items()}
    for k, v in config_dict.items():
        if isinstance(v, torch.dtype):
            config_dict[k] = str(v)
    with open(os.path.join(cfg.output_dir, "config.yaml"), "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)

    tb_dir = os.path.join(cfg.output_dir, "tensorboard")
    writer = SummaryWriter(log_dir=tb_dir)

    # Data.
    train_loader, val_loader, test_loader, lt_class_counts = build_dataloaders(cfg)
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    if test_loader is not None:
        print(f"Test batches:  {len(test_loader)} (separate test set)")
    if lt_class_counts is not None:
        total_lt = sum(lt_class_counts.values())
        min_cls = min(lt_class_counts.values())
        max_cls = max(lt_class_counts.values())
        print(
            f"Long-tail: imbalance_factor={cfg.imbalance_factor}, "
            f"total_train={total_lt}, max_class={max_cls}, min_class={min_cls}"
        )

    # Model.
    model = build_model(cfg, device)
    features = register_feature_capture(model)

    # DCSR loss (optional).
    dcsr_loss_fn: DCSRLoss | None = None
    if cfg.use_dcsr:
        # Infer feature dim from model config.
        feature_dim = model.num_features
        dcsr_loss_fn = DCSRLoss(
            feature_dim=feature_dim,
            top_k=cfg.dcsr_top_k,
            gamma=cfg.dcsr_gamma,
            ema_beta=cfg.dcsr_ema_beta,
        ).to(device)
        print(f"DCSRLoss initialized: feature_dim={feature_dim}, gamma={cfg.dcsr_gamma}")

    # DeCov loss (optional).
    decov_loss_fn = None
    if cfg.use_decov:
        from src.decov_loss import DeCovLoss
        decov_loss_fn = DeCovLoss(gamma=cfg.decov_gamma).to(device)
        print(f"DeCovLoss initialized: gamma={cfg.decov_gamma}")

    # CovReg loss (optional).
    covreg_loss_fn = None
    if cfg.use_covreg:
        from src.covreg_loss import CovRegLoss
        covreg_loss_fn = CovRegLoss(gamma=cfg.covreg_gamma).to(device)
        print(f"CovRegLoss initialized: gamma={cfg.covreg_gamma}")

    # VCReg loss (optional).
    vcreg_loss_fn = None
    if cfg.use_vcreg:
        from src.vcreg_loss import VCRegLoss
        vcreg_loss_fn = VCRegLoss(
            gamma_var=cfg.vcreg_gamma_var,
            gamma_cov=cfg.vcreg_gamma_cov,
        ).to(device)
        print(f"VCRegLoss initialized: gamma_var={cfg.vcreg_gamma_var}, gamma_cov={cfg.vcreg_gamma_cov}")

    # DCSR v2 loss (optional).
    dcsr_v2_loss_fn: DCSRv2Loss | None = None
    if cfg.use_dcsr_v2:
        feature_dim = model.num_features
        dcsr_v2_loss_fn = DCSRv2Loss(
            feature_dim=feature_dim,
            top_k=cfg.dcsr_top_k,
            gamma_shape=cfg.dcsr_v2_gamma_shape,
            gamma_decor=cfg.dcsr_v2_gamma_decor,
            eps=cfg.dcsr_v2_eps,
            loss_type=cfg.dcsr_v2_loss_type,
            use_dual_objective=cfg.dcsr_v2_use_dual,
            dim_buffer_size=cfg.dcsr_v2_dim_buffer,
            alpha_warmup_steps=cfg.dcsr_v2_alpha_warmup,
            stein_covbuf_batches=cfg.dcsr_v2_stein_covbuf_batches,
            stein_gamma_warmup_steps=cfg.dcsr_v2_stein_gamma_warmup_steps,
            stein_target_tail_k=cfg.dcsr_v2_stein_target_tail_k,
            stein_target_mix_rho=cfg.dcsr_v2_stein_target_mix_rho,
            stein_jitter=cfg.dcsr_v2_stein_jitter,
            stein_proj_dim=cfg.dcsr_v2_stein_proj_dim,
            alpha_mode=cfg.dcsr_v2_alpha_mode,
            fixed_alpha=cfg.dcsr_v2_fixed_alpha,
            alpha_range_lo=cfg.dcsr_v2_alpha_range_lo,
            alpha_range_hi=cfg.dcsr_v2_alpha_range_hi,
            target_shape=cfg.dcsr_v2_target_shape,
            cov_shrinkage=cfg.cov_shrinkage,
            cov_shrinkage_eps=cfg.cov_shrinkage_eps,
        ).to(device)
        print(
            f"DCSRv2Loss initialized: feature_dim={feature_dim}, "
            f"gamma_shape={cfg.dcsr_v2_gamma_shape}, "
            f"gamma_decor={cfg.dcsr_v2_gamma_decor}, "
            f"loss_type={cfg.dcsr_v2_loss_type}, "
            f"alpha_mode={cfg.dcsr_v2_alpha_mode}, "
            f"target_shape={cfg.dcsr_v2_target_shape}"
        )
        if cfg.dcsr_v2_loss_type == "stein" and cfg.dcsr_v2_stein_covbuf_batches > 0:
            print(
                f"  Stein covbuf: batches={cfg.dcsr_v2_stein_covbuf_batches}, "
                f"jitter={cfg.dcsr_v2_stein_jitter}, "
                f"gamma_warmup={cfg.dcsr_v2_stein_gamma_warmup_steps}, "
                f"tail_k={cfg.dcsr_v2_stein_target_tail_k}, "
                f"mix_rho={cfg.dcsr_v2_stein_target_mix_rho}"
            )

    # Long-tail loss functions (optional, require lt_class_counts).
    ldam_loss_fn = None
    balanced_softmax_loss_fn = None
    logit_adj_loss_fn = None

    if lt_class_counts is not None:
        cls_num_list = [lt_class_counts.get(c, 0) for c in range(cfg.num_classes)]
    else:
        cls_num_list = None

    if cfg.use_ldam_drw:
        from src.ldam_loss import LDAMLoss
        if cls_num_list is None:
            print("WARNING: --use_ldam_drw requires --imbalance_factor > 0. Falling back to CE.")
        else:
            drw_start = max(1, int(0.8 * cfg.epochs))
            ldam_loss_fn = LDAMLoss(
                cls_num_list=cls_num_list,
                max_m=cfg.ldam_max_m,
                s=cfg.ldam_s,
                drw_start_epoch=drw_start,
            ).to(device)
            print(f"LDAMLoss initialized: max_m={cfg.ldam_max_m}, s={cfg.ldam_s}, drw_start_epoch={drw_start}")

    if cfg.use_balanced_softmax:
        from src.balanced_softmax import BalancedSoftmaxLoss
        if cls_num_list is None:
            print("WARNING: --use_balanced_softmax requires --imbalance_factor > 0. Falling back to CE.")
        else:
            balanced_softmax_loss_fn = BalancedSoftmaxLoss(cls_num_list=cls_num_list).to(device)
            print("BalancedSoftmaxLoss initialized.")

    if cfg.use_logit_adjustment:
        from src.logit_adjustment import LogitAdjustedLoss
        if cls_num_list is None:
            print("WARNING: --use_logit_adjustment requires --imbalance_factor > 0. Falling back to CE.")
        else:
            logit_adj_loss_fn = LogitAdjustedLoss(
                cls_num_list=cls_num_list, tau=cfg.logit_adj_tau,
            ).to(device)
            print(f"LogitAdjustedLoss initialized: tau={cfg.logit_adj_tau}")

    # Optimizer and scheduler.
    if cfg.use_sam:
        from src.sam import SAM
        optimizer = SAM(
            model.parameters(),
            base_optimizer_cls=AdamW,
            rho=cfg.sam_rho,
            lr=cfg.lr,
            weight_decay=cfg.weight_decay,
        )
        print(f"SAM optimizer initialized: rho={cfg.sam_rho}")
    else:
        optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # Training loop.
    best_val_acc = 0.0
    best_val_f1 = 0.0
    global_step = 0
    history: dict[str, list[float]] = {
        "train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [],
    }
    epoch_log: list[dict[str, float]] = []

    print(f"\nStarting training for {cfg.epochs} epochs...\n")
    t_start = time.time()

    epoch_extras: list[dict] = []
    for epoch in range(1, cfg.epochs + 1):
        # Train.
        train_loss, train_acc, global_step, extra = train_one_epoch(
            model, train_loader, optimizer, device, features,
            dcsr_loss_fn, cfg, epoch, writer, global_step,
            decov_loss_fn=decov_loss_fn, covreg_loss_fn=covreg_loss_fn,
            vcreg_loss_fn=vcreg_loss_fn, dcsr_v2_loss_fn=dcsr_v2_loss_fn,
            ldam_loss_fn=ldam_loss_fn,
            balanced_softmax_loss_fn=balanced_softmax_loss_fn,
            logit_adj_loss_fn=logit_adj_loss_fn,
        )
        epoch_extras.append(extra)

        # Scheduler step (every epoch, independent of validation).
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        # Record training history every epoch.
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)

        # TensorBoard training metrics every epoch.
        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("train/accuracy", train_acc, epoch)
        writer.add_scalar("lr", current_lr, epoch)

        # Validate every 5 epochs or on the last epoch.
        run_validation = (epoch % 5 == 0) or (epoch == cfg.epochs)
        if run_validation:
            val_loss, val_acc, val_f1 = validate(model, val_loader, device)

            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)

            # Accumulate per-epoch log.
            epoch_log.append({
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "lr": current_lr,
            })

            # TensorBoard validation metrics.
            writer.add_scalar("val/loss", val_loss, epoch)
            writer.add_scalar("val/accuracy", val_acc, epoch)
            writer.add_scalar("val/macro_f1", val_f1, epoch)

            # Track best.
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), os.path.join(cfg.output_dir, "best_model.pt"))
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1

            # Eigenvalue spectrum plot (DCSR only).
            if cfg.use_dcsr and dcsr_loss_fn is not None and "hidden" in features:
                # Compute warmup_scale for epoch-level logging (same formula as in
                # train_one_epoch so the plot annotation stays consistent).
                if cfg.dcsr_warmup_epochs > 0:
                    warmup_scale = min(1.0, epoch / cfg.dcsr_warmup_epochs)
                else:
                    warmup_scale = 1.0
                dcsr_info = dcsr_loss_fn(features["hidden"])
                alpha_c = dcsr_info["alpha_c"].item()
                eigenvalues = dcsr_info["eigenvalues"]
                spec_path = plot_eigenvalue_spectrum(eigenvalues, alpha_c, epoch, cfg.output_dir)
                writer.add_scalar("dcsr/effective_gamma", cfg.dcsr_gamma * warmup_scale, epoch)
                print(f"  Spectrum plot saved: {spec_path}")

            print(
                f"Epoch {epoch:3d}/{cfg.epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {100*train_acc:.1f}% | "
                f"Val Loss: {val_loss:.4f} Acc: {100*val_acc:.1f}% F1: {val_f1:.4f} | "
                f"LR: {current_lr:.2e}"
            )
        else:
            print(
                f"Epoch {epoch:3d}/{cfg.epochs} | "
                f"Train Loss: {train_loss:.4f} Acc: {100*train_acc:.1f}% | "
                f"LR: {current_lr:.2e} (val skipped)"
            )

    # ----------------------------------------------------------------
    # cRT (Classifier Re-Training): freeze backbone, re-init and retrain classifier.
    # ----------------------------------------------------------------
    if cfg.use_crt and cfg.crt_epochs > 0:
        print(f"\n--- cRT Stage: retraining classifier for {cfg.crt_epochs} epochs ---")
        # Freeze all parameters.
        for param in model.parameters():
            param.requires_grad = False
        # Re-initialize classifier (the final linear layer).
        classifier = model.get_classifier()
        if hasattr(classifier, "reset_parameters"):
            classifier.reset_parameters()
        else:
            # Manual re-init for nn.Linear.
            nn.init.kaiming_normal_(classifier.weight)
            if classifier.bias is not None:
                nn.init.zeros_(classifier.bias)
        # Unfreeze classifier parameters.
        for param in classifier.parameters():
            param.requires_grad = True

        # Create class-balanced sampler for cRT.
        from torch.utils.data import WeightedRandomSampler
        from src.subset_sampler import _get_targets
        crt_targets = list(_get_targets(train_loader.dataset))
        from collections import Counter
        crt_class_counts = Counter(crt_targets)
        crt_sample_weights = [1.0 / crt_class_counts[t] for t in crt_targets]
        crt_sampler = WeightedRandomSampler(
            weights=crt_sample_weights,
            num_samples=len(crt_sample_weights),
            replacement=True,
        )
        pin = torch.cuda.is_available()
        crt_loader = DataLoader(
            train_loader.dataset,
            batch_size=cfg.batch_size,
            sampler=crt_sampler,
            num_workers=cfg.num_workers,
            pin_memory=pin,
            drop_last=True,
            persistent_workers=cfg.num_workers > 0,
        )

        crt_optimizer = AdamW(classifier.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        crt_scheduler = CosineAnnealingLR(crt_optimizer, T_max=cfg.crt_epochs)

        for crt_epoch in range(1, cfg.crt_epochs + 1):
            model.train()
            crt_loss_sum = 0.0
            crt_correct = 0
            crt_total = 0
            for images, labels in tqdm(crt_loader, desc=f"cRT Epoch {crt_epoch}", leave=False):
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                logits = model(images)
                loss = F.cross_entropy(logits, labels)
                crt_optimizer.zero_grad()
                loss.backward()
                crt_optimizer.step()
                crt_loss_sum += loss.item() * images.size(0)
                _, pred = logits.max(dim=1)
                crt_correct += pred.eq(labels).sum().item()
                crt_total += labels.size(0)
            crt_scheduler.step()
            crt_val_loss, crt_val_acc, crt_val_f1 = validate(model, val_loader, device)
            print(
                f"  cRT {crt_epoch}/{cfg.crt_epochs} | "
                f"Train Loss: {crt_loss_sum/crt_total:.4f} Acc: {100*crt_correct/crt_total:.1f}% | "
                f"Val Acc: {100*crt_val_acc:.1f}% F1: {crt_val_f1:.4f}"
            )
            if crt_val_acc > best_val_acc:
                best_val_acc = crt_val_acc
                torch.save(model.state_dict(), os.path.join(cfg.output_dir, "best_model.pt"))
            if crt_val_f1 > best_val_f1:
                best_val_f1 = crt_val_f1

        # Unfreeze all for any subsequent operations.
        for param in model.parameters():
            param.requires_grad = True

    elapsed = time.time() - t_start
    writer.close()

    # Save final checkpoint.
    torch.save(model.state_dict(), os.path.join(cfg.output_dir, "final_model.pt"))

    # Save train_log.csv.
    if epoch_log:
        log_path = os.path.join(cfg.output_dir, "train_log.csv")
        with open(log_path, "w", newline="") as f:
            csv_writer = csv.DictWriter(f, fieldnames=epoch_log[0].keys())
            csv_writer.writeheader()
            csv_writer.writerows(epoch_log)
        print(f"Training log saved: {log_path}")

    # ----------------------------------------------------------------
    # Eigenvalue spectrum snapshot (spectrum.npz)
    # ----------------------------------------------------------------
    _save_spectrum(model, val_loader, features, device, cfg)

    # ----------------------------------------------------------------
    # Test-set evaluation (when val_split created a separate test set).
    # ----------------------------------------------------------------
    # Load best model for final evaluation.
    best_model_path = os.path.join(cfg.output_dir, "best_model.pt")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        print("Loaded best model for final evaluation.")

    final_val_acc = history["val_acc"][-1] if history["val_acc"] else 0.0
    final_val_f1 = epoch_log[-1]["val_macro_f1"] if epoch_log else 0.0
    test_acc = None
    test_f1 = None
    if test_loader is not None:
        test_loss, test_acc, test_f1 = validate(model, test_loader, device)
        print(f"Test Acc: {100*test_acc:.2f}%  Test F1: {test_f1:.4f}")

    # Save metrics.json.
    final_train_acc = history["train_acc"][-1] if history["train_acc"] else 0.0
    final_train_loss = history["train_loss"][-1] if history["train_loss"] else 0.0
    metrics = {
        "best_val_acc": best_val_acc,
        "best_val_f1": best_val_f1,
        "final_val_acc": final_val_acc,
        "final_val_f1": final_val_f1,
        "final_train_acc": final_train_acc,
        "final_train_loss": final_train_loss,
        "generalization_gap": final_train_acc - final_val_acc,
    }
    if test_acc is not None:
        metrics["test_acc"] = test_acc
    if test_f1 is not None:
        metrics["test_f1"] = test_f1

    # Per-class accuracy breakdown for long-tail experiments.
    if lt_class_counts is not None and test_loader is not None:
        lt_metrics = _evaluate_per_class(
            model, test_loader, device, cfg.num_classes, lt_class_counts,
        )
        metrics.update(lt_metrics)
        print(
            f"Long-tail eval: balanced_acc={lt_metrics['balanced_acc']:.4f}, "
            f"many={lt_metrics['many_shot_acc']:.4f}, "
            f"medium={lt_metrics['medium_shot_acc']:.4f}, "
            f"few={lt_metrics['few_shot_acc']:.4f}"
        )

    # ----------------------------------------------------------------
    # Aggregate stability metrics from epoch extras.
    # ----------------------------------------------------------------
    all_grad_norms: list[float] = []
    all_condition_numbers: list[float] = []
    total_nan_count = 0
    for _extra in epoch_extras:
        all_grad_norms.extend(_extra.get("grad_norms", []))
        all_condition_numbers.extend(_extra.get("condition_numbers", []))
        total_nan_count += _extra.get("nan_count", 0)

    metrics["elapsed_seconds"] = elapsed
    metrics["runtime_per_epoch"] = elapsed / cfg.epochs
    if torch.cuda.is_available():
        metrics["peak_memory_gb"] = torch.cuda.max_memory_allocated() / (1024**3)
    if all_grad_norms:
        metrics["grad_norm_mean"] = float(np.mean(all_grad_norms))
        metrics["grad_norm_max"] = float(np.max(all_grad_norms))
    if all_condition_numbers:
        metrics["condition_number_mean"] = float(np.mean(all_condition_numbers))
    metrics["nan_count"] = total_nan_count
    metrics["nan_rate"] = total_nan_count / max(1, sum(len(loader) for loader in [train_loader]) * cfg.epochs)

    # Compute off-diag energy and proxy gap from final features.
    if "hidden" in features:
        with torch.no_grad():
            H = features["hidden"]
            H_bar = H - H.mean(dim=0, keepdim=True)
            cov = (1.0 / (H_bar.shape[0] - 1)) * H_bar.T @ H_bar
            # Off-diagonal energy.
            diag_c = torch.diag(torch.diag(cov))
            off_diag = cov - diag_c
            metrics["off_diag_energy"] = float((off_diag ** 2).sum().item() / cov.shape[0])
            # Eigenvalues for proxy gap and effective rank.
            if cov.device.type == "mps":
                eigs = torch.linalg.eigvalsh(cov.cpu()).to(cov.device)
            else:
                eigs = torch.linalg.eigvalsh(cov)
            eigs = eigs.flip(0)  # descending
            eigs_pos = eigs.clamp(min=1e-12)
            # Effective rank.
            p = eigs_pos / eigs_pos.sum()
            metrics["effective_rank"] = float(torch.exp(-torch.sum(p * torch.log(p))).item())
            # Proxy gap: ||log(eigenvalues) - log(sorted_diag)||
            K = min(128, cov.shape[0])
            top_eigs = eigs_pos[:K]
            sorted_diag = torch.sort(torch.diag(cov), descending=True).values[:K].clamp(min=1e-12)
            metrics["proxy_gap"] = float(torch.norm(torch.log(top_eigs) - torch.log(sorted_diag)).item())

    with open(os.path.join(cfg.output_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    # Summary dict (superset, returned to caller).
    results = {
        "best_val_acc": best_val_acc,
        "best_val_f1": best_val_f1,
        "final_train_loss": final_train_loss,
        "final_train_acc": final_train_acc,
        "final_val_loss": history["val_loss"][-1] if history["val_loss"] else 0.0,
        "final_val_acc": final_val_acc,
        "final_val_f1": final_val_f1,
        "elapsed_seconds": elapsed,
    }
    if test_acc is not None:
        results["test_acc"] = test_acc
    if test_f1 is not None:
        results["test_f1"] = test_f1

    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    active = []
    if cfg.use_dcsr: active.append(f"DCSR(g={cfg.dcsr_gamma})")
    if cfg.use_dcsr_v2: active.append(f"DCSRv2(shape={cfg.dcsr_v2_gamma_shape},decor={cfg.dcsr_v2_gamma_decor},{cfg.dcsr_v2_loss_type})")
    if cfg.use_label_smoothing: active.append(f"LS({cfg.label_smoothing})")
    if cfg.drop_path_rate > 0: active.append(f"DropPath({cfg.drop_path_rate})")
    if cfg.use_spectral_norm: active.append("SpectralNorm")
    if cfg.use_decov: active.append(f"DeCov(g={cfg.decov_gamma})")
    if cfg.use_covreg: active.append(f"CovReg(g={cfg.covreg_gamma})")
    if cfg.use_vcreg: active.append(f"VCReg(var={cfg.vcreg_gamma_var},cov={cfg.vcreg_gamma_cov})")
    if cfg.use_mixup: active.append(f"Mixup(a={cfg.mixup_alpha})")
    if cfg.use_cutmix: active.append(f"CutMix(a={cfg.cutmix_alpha})")
    if cfg.use_randaugment: active.append(f"RandAug(n={cfg.randaugment_n},m={cfg.randaugment_m})")
    if cfg.use_sam: active.append(f"SAM(rho={cfg.sam_rho})")
    if cfg.use_ldam_drw: active.append("LDAM-DRW")
    if cfg.use_balanced_softmax: active.append("BalancedSoftmax")
    if cfg.use_logit_adjustment: active.append(f"LogitAdj(tau={cfg.logit_adj_tau})")
    if cfg.use_crt: active.append(f"cRT(ep={cfg.crt_epochs})")
    mode = " + ".join(active) if active else "Baseline"
    print(f"Model:          {cfg.model_name}")
    print(f"Dataset:        {cfg.dataset}")
    print(f"Mode:           {mode}")
    print(f"Epochs:         {cfg.epochs}")
    print(f"Best Val Acc:   {100*best_val_acc:.2f}%")
    print(f"Best Val F1:    {best_val_f1:.4f}")
    print(f"Final Val Acc:  {100*final_val_acc:.2f}%")
    print(f"Final Val F1:   {final_val_f1:.4f}")
    print(f"Final Val Loss: {results['final_val_loss']:.4f}")
    if test_acc is not None:
        print(f"Test Acc:       {100*test_acc:.2f}%")
        print(f"Test F1:        {test_f1:.4f}")
    print(f"Elapsed Time:   {elapsed:.1f}s")
    print(f"Output Dir:     {cfg.output_dir}")
    print(f"TensorBoard:    tensorboard --logdir {tb_dir}")
    print("=" * 60)

    return results


if __name__ == "__main__":
    cfg = config_from_args()
    train(cfg)
