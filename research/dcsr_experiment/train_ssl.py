"""SSL (Self-Supervised Learning) training script with optional DCSR regularization.

Implements VICReg and Barlow Twins on CIFAR-100 and STL-10, with optional
DCSRv2 spectral regularization as an add-on loss. After pretraining, evaluates
learned representations via linear probe on frozen backbone features.

Based on:
    Bardes et al. (2022), "VICReg: Variance-Invariance-Covariance Regularization
        for Self-Supervised Learning", ICLR 2022.
    Zbontar et al. (2021), "Barlow Twins: Self-Supervised Learning via Redundancy
        Reduction", ICML 2021.

Usage:
    # VICReg baseline on CIFAR-100
    python train_ssl.py --method vicreg --dataset cifar100

    # Barlow Twins + DCSR on STL-10
    python train_ssl.py --method barlow --dataset stl10 --use_dcsr

    # Quick smoke test
    python train_ssl.py --method vicreg --dataset cifar100 --epochs 1 --probe_epochs 1
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torchvision import datasets, transforms
from tqdm import tqdm

import timm

# ---------------------------------------------------------------------------
# Ensure the src package is importable when running from dcsr_experiment/.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from src.dcsr_v2_loss import DCSRv2Loss


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class SSLConfig:
    """All hyperparameters and paths for a single SSL training run."""

    # SSL method
    method: str = "vicreg"  # 'vicreg' or 'barlow'

    # Data
    dataset: str = "cifar100"
    data_dir: str = "./data"
    num_workers: int = 4

    # Model
    backbone: str = "resnet50"
    projector_dim: int = 8192

    # Training
    epochs: int = 200
    batch_size: int = 256
    lr: float = 3e-4
    wd: float = 1e-4
    seed: int = 0

    # VICReg hyperparameters
    lambda_inv: float = 25.0
    lambda_var: float = 25.0
    lambda_cov: float = 1.0
    lambda_cov_scale: float = 1.0  # Multiplier for lambda_cov (0.0 to disable, 0.25 to reduce)

    # Barlow Twins hyperparameters
    lambda_bt: float = 5e-3

    # DCSR integration
    use_dcsr: bool = False
    dcsr_apply_on: str = "projector"  # 'projector' or 'backbone'
    dcsr_gamma_shape: float = 0.1
    dcsr_gamma_decor: float = 0.05
    dcsr_top_k: int = 128

    # Linear probe
    probe_epochs: int = 100
    probe_lr: float = 0.01

    # Logging
    output_dir: str = "./outputs/ssl/"
    log_interval: int = 50  # batches


def config_from_args() -> SSLConfig:
    """Build an SSLConfig from command-line arguments."""
    parser = argparse.ArgumentParser(
        description="SSL pretraining (VICReg / Barlow Twins) with optional DCSR."
    )
    cfg = SSLConfig()
    for name, default in vars(cfg).items():
        arg_type = type(default)
        if arg_type is bool:
            if not default:
                parser.add_argument(f"--{name}", action="store_true", default=default)
            else:
                parser.add_argument(
                    f"--no_{name}", dest=name, action="store_false", default=default,
                )
        else:
            parser.add_argument(f"--{name}", type=arg_type, default=default)
    args = parser.parse_args()
    return SSLConfig(**vars(args))


# ============================================================================
# Dataset configuration
# ============================================================================

SSL_DATASET_CONFIGS = {
    "cifar100": {
        "num_classes": 100,
        "mean": (0.5071, 0.4867, 0.4408),
        "std": (0.2675, 0.2565, 0.2761),
        "make_train": lambda r, t, d: datasets.CIFAR100(
            root=r, train=True, download=d, transform=t,
        ),
        "make_val": lambda r, t, d: datasets.CIFAR100(
            root=r, train=False, download=d, transform=t,
        ),
    },
    "stl10": {
        "num_classes": 10,
        "mean": (0.4467, 0.4398, 0.4066),
        "std": (0.2603, 0.2566, 0.2713),
        "make_train": lambda r, t, d: datasets.STL10(
            root=r, split="train+unlabeled", download=d, transform=t,
        ),
        "make_val": lambda r, t, d: datasets.STL10(
            root=r, split="test", download=d, transform=t,
        ),
        # For linear probe, we need labeled train split only.
        "make_train_labeled": lambda r, t, d: datasets.STL10(
            root=r, split="train", download=d, transform=t,
        ),
    },
}


# ============================================================================
# SSL augmentation
# ============================================================================

class SSLTransform:
    """Generates two randomly augmented views of the same image.

    Standard SSL augmentation pipeline following VICReg / Barlow Twins:
    RandomResizedCrop, HorizontalFlip, ColorJitter, Grayscale, GaussianBlur,
    Normalize.
    """

    def __init__(self, mean: tuple[float, ...], std: tuple[float, ...]) -> None:
        self.transform = transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomApply([
                transforms.ColorJitter(0.4, 0.4, 0.2, 0.1),
            ], p=0.8),
            transforms.RandomGrayscale(p=0.2),
            transforms.RandomApply([
                transforms.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
            ], p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    def __call__(self, x):
        return self.transform(x), self.transform(x)


# ============================================================================
# SSL Model: backbone + projector
# ============================================================================

class Projector(nn.Module):
    """3-layer MLP projector: dim -> 8192 -> 8192 -> 8192 with BN + ReLU."""

    def __init__(self, input_dim: int, proj_dim: int = 8192) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SSLModel(nn.Module):
    """SSL model: backbone (ResNet-50) + projector MLP.

    The backbone produces pooled features of shape (B, backbone_dim).
    The projector maps these to (B, proj_dim) for SSL loss computation.
    """

    def __init__(self, backbone_name: str = "resnet50", proj_dim: int = 8192) -> None:
        super().__init__()
        # num_classes=0 removes the classification head, returns pooled features.
        self.backbone = timm.create_model(backbone_name, pretrained=False, num_classes=0)
        self.backbone_dim: int = int(self.backbone.num_features)
        self.projector = Projector(self.backbone_dim, proj_dim)

    def forward(
        self, x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward pass returning both backbone and projector outputs.

        Args:
            x: Input images of shape (B, C, H, W).

        Returns:
            backbone_out: Pooled backbone features (B, backbone_dim).
            projector_out: Projector output (B, proj_dim).
        """
        backbone_out = self.backbone(x)
        projector_out = self.projector(backbone_out)
        return backbone_out, projector_out


# ============================================================================
# SSL Losses
# ============================================================================

def off_diagonal(x: torch.Tensor) -> torch.Tensor:
    """Return a flattened view of the off-diagonal elements of a square matrix."""
    n = x.shape[0]
    assert x.shape[1] == n
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


def vicreg_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    lambda_inv: float = 25.0,
    lambda_var: float = 25.0,
    lambda_cov: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute VICReg loss (Bardes et al., 2022).

    Args:
        z1, z2: Projector outputs for the two views, shape (B, D).
        lambda_inv: Weight for invariance (MSE) term.
        lambda_var: Weight for variance (hinge) term.
        lambda_cov: Weight for covariance term.

    Returns:
        loss: Scalar loss tensor.
        info: Dict of detached component values for logging.
    """
    B, D = z1.shape

    # Invariance: MSE between the two views.
    inv_loss = F.mse_loss(z1, z2)

    # Variance: hinge loss on per-dimension std for each view.
    std1 = torch.sqrt(z1.var(dim=0) + 1e-4)
    std2 = torch.sqrt(z2.var(dim=0) + 1e-4)
    var_loss = (
        torch.clamp(1.0 - std1, min=0.0).mean()
        + torch.clamp(1.0 - std2, min=0.0).mean()
    )

    # Covariance: penalize off-diagonal of covariance matrix for each view.
    z1_centered = z1 - z1.mean(dim=0)
    z2_centered = z2 - z2.mean(dim=0)
    cov1 = (z1_centered.T @ z1_centered) / (B - 1)
    cov2 = (z2_centered.T @ z2_centered) / (B - 1)
    cov_loss = (
        off_diagonal(cov1).pow(2).sum() / D
        + off_diagonal(cov2).pow(2).sum() / D
    )

    loss = lambda_inv * inv_loss + lambda_var * var_loss + lambda_cov * cov_loss

    info = {
        "inv_loss": inv_loss.item(),
        "var_loss": var_loss.item(),
        "cov_loss": cov_loss.item(),
    }
    return loss, info


def barlow_twins_loss(
    z1: torch.Tensor,
    z2: torch.Tensor,
    lambda_bt: float = 5e-3,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Barlow Twins loss (Zbontar et al., 2021).

    Args:
        z1, z2: Projector outputs for the two views, shape (B, D).
        lambda_bt: Weight for off-diagonal terms.

    Returns:
        loss: Scalar loss tensor.
        info: Dict of detached component values for logging.
    """
    B, D = z1.shape

    # Normalize along batch dimension.
    z1_norm = (z1 - z1.mean(dim=0)) / (z1.std(dim=0) + 1e-4)
    z2_norm = (z2 - z2.mean(dim=0)) / (z2.std(dim=0) + 1e-4)

    # Cross-correlation matrix.
    C = (z1_norm.T @ z2_norm) / B

    # Loss: diagonal should be 1 (on_diag), off-diagonal should be 0.
    on_diag = (C.diagonal() - 1.0).pow(2).sum()
    off_diag = off_diagonal(C).pow(2).sum()

    loss = on_diag + lambda_bt * off_diag

    info = {
        "on_diag_loss": on_diag.item(),
        "off_diag_loss": off_diag.item(),
    }
    return loss, info


# ============================================================================
# Data loaders
# ============================================================================

def build_ssl_dataloaders(cfg: SSLConfig) -> DataLoader:
    """Build the SSL pretraining dataloader with dual-view augmentation."""
    ds_cfg = SSL_DATASET_CONFIGS[cfg.dataset]
    mean, std = ds_cfg["mean"], ds_cfg["std"]

    ssl_transform = SSLTransform(mean, std)
    train_dataset = ds_cfg["make_train"](cfg.data_dir, ssl_transform, True)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    return train_loader


def build_probe_dataloaders(
    cfg: SSLConfig,
) -> tuple[DataLoader, DataLoader]:
    """Build train/val dataloaders for linear probe evaluation.

    Uses standard single-view transforms (no SSL augmentation).
    For STL-10, uses the labeled train split (not train+unlabeled).
    """
    ds_cfg = SSL_DATASET_CONFIGS[cfg.dataset]
    mean, std = ds_cfg["mean"], ds_cfg["std"]

    # Simple deterministic transform for feature extraction.
    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    # For STL-10, use the labeled train split for probe (not train+unlabeled).
    # For other datasets, reuse make_train with the eval transform.
    if "make_train_labeled" in ds_cfg:
        train_dataset = ds_cfg["make_train_labeled"](cfg.data_dir, eval_transform, True)
    else:
        # Directly construct the labeled train dataset with eval transform.
        # We cannot reuse make_train because the SSL loader was created with
        # a dual-view SSLTransform; here we need a single-view eval transform.
        if cfg.dataset == "cifar100":
            train_dataset = datasets.CIFAR100(
                root=cfg.data_dir, train=True, download=True, transform=eval_transform,
            )
        else:
            raise ValueError(
                f"Dataset {cfg.dataset!r} missing 'make_train_labeled' for probe."
            )

    val_dataset = ds_cfg["make_val"](cfg.data_dir, eval_transform, True)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader


# ============================================================================
# Device selection
# ============================================================================

def get_device() -> torch.device:
    """Select the best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================================
# Effective rank (for logging)
# ============================================================================

def compute_effective_rank(z: torch.Tensor) -> float:
    """Compute the effective rank of a representation matrix.

    Effective rank = exp(entropy of normalized singular values).
    Measures how many dimensions are actively used.
    """
    # Singular values of the centered representation.
    z_centered = z - z.mean(dim=0)
    try:
        s = torch.linalg.svdvals(z_centered)
    except RuntimeError:
        # Fallback for MPS or other backends.
        s = torch.linalg.svdvals(z_centered.cpu()).to(z.device)

    # Normalize to a probability distribution.
    p = s / (s.sum() + 1e-8)
    p = p[p > 1e-8]  # filter near-zero values

    # Shannon entropy -> effective rank.
    entropy = -(p * torch.log(p)).sum()
    return torch.exp(entropy).item()


# ============================================================================
# SSL Pretraining Loop
# ============================================================================

def train_ssl(cfg: SSLConfig) -> dict:
    """Full SSL pretraining loop followed by linear probe evaluation.

    Returns a dict of final metrics.
    """
    # Reproducibility.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    device = get_device()
    print(f"Device: {device}")
    print(f"Method: {cfg.method}")
    print(f"Backbone: {cfg.backbone}")
    print(f"Dataset: {cfg.dataset}")
    print(f"DCSR: {'enabled' if cfg.use_dcsr else 'disabled'}")
    if cfg.use_dcsr:
        print(f"  apply_on={cfg.dcsr_apply_on}, gamma_shape={cfg.dcsr_gamma_shape}, "
              f"gamma_decor={cfg.dcsr_gamma_decor}, top_k={cfg.dcsr_top_k}")

    # Directories.
    os.makedirs(cfg.output_dir, exist_ok=True)
    tb_dir = os.path.join(cfg.output_dir, "tensorboard")
    writer = SummaryWriter(log_dir=tb_dir)

    # Data.
    train_loader = build_ssl_dataloaders(cfg)
    print(f"SSL train batches: {len(train_loader)}")

    # Model.
    model = SSLModel(backbone_name=cfg.backbone, proj_dim=cfg.projector_dim)
    model = model.to(device)
    backbone_dim = model.backbone_dim
    print(f"Backbone dim: {backbone_dim}, Projector dim: {cfg.projector_dim}")

    # DCSR loss (optional).
    dcsr_loss_fn: DCSRv2Loss | None = None
    if cfg.use_dcsr:
        dcsr_feature_dim = cfg.projector_dim if cfg.dcsr_apply_on == "projector" else backbone_dim
        use_dual = cfg.dcsr_gamma_decor > 0.0
        dcsr_loss_fn = DCSRv2Loss(
            feature_dim=dcsr_feature_dim,
            top_k=cfg.dcsr_top_k,
            gamma_shape=cfg.dcsr_gamma_shape,
            gamma_decor=cfg.dcsr_gamma_decor,
            use_dual_objective=use_dual,
        ).to(device)
        mode_str = "shape+decor" if use_dual else "shape-only"
        print(f"DCSRv2Loss initialized: feature_dim={dcsr_feature_dim}, mode={mode_str}")

    # Optimizer and scheduler.
    optimizer = AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.wd)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    # ---- Training loop ----
    print(f"\nStarting SSL pretraining for {cfg.epochs} epochs...\n")
    t_start = time.time()
    global_step = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        epoch_ssl_loss = 0.0
        epoch_dcsr_shape = 0.0
        epoch_dcsr_decor = 0.0
        epoch_total_loss = 0.0
        epoch_vicreg_var = 0.0
        epoch_vicreg_cov = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", leave=False)
        for batch_idx, (views, _labels) in enumerate(pbar):
            # views is a tuple (view1, view2) from SSLTransform.
            x1, x2 = views
            x1 = x1.to(device, non_blocking=True)
            x2 = x2.to(device, non_blocking=True)

            # Forward pass: both views through backbone + projector.
            backbone_out1, proj_out1 = model(x1)
            backbone_out2, proj_out2 = model(x2)

            # SSL loss.
            if cfg.method == "vicreg":
                ssl_loss, ssl_info = vicreg_loss(
                    proj_out1, proj_out2,
                    lambda_inv=cfg.lambda_inv,
                    lambda_var=cfg.lambda_var,
                    lambda_cov=cfg.lambda_cov * cfg.lambda_cov_scale,
                )
            elif cfg.method in ("barlow", "barlow_twins"):
                ssl_loss, ssl_info = barlow_twins_loss(
                    proj_out1, proj_out2,
                    lambda_bt=cfg.lambda_bt,
                )
            else:
                raise ValueError(f"Unknown SSL method: {cfg.method!r}")

            total_loss = ssl_loss

            # Optional DCSR loss.
            dcsr_info = None
            if cfg.use_dcsr and dcsr_loss_fn is not None:
                if cfg.dcsr_apply_on == "projector":
                    # Apply DCSR on concatenated projector outputs from both views.
                    dcsr_repr = torch.cat([proj_out1, proj_out2], dim=0)
                else:
                    # Apply DCSR on concatenated backbone outputs from both views.
                    dcsr_repr = torch.cat([backbone_out1, backbone_out2], dim=0)

                dcsr_info = dcsr_loss_fn(dcsr_repr)
                # DCSR loss is already weighted by gamma_shape and gamma_decor inside
                # DCSRv2Loss.forward(), so we add it directly.
                total_loss = total_loss + dcsr_info["loss"]

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

            # Accumulate metrics.
            epoch_ssl_loss += ssl_loss.item()
            epoch_total_loss += total_loss.item()
            if dcsr_info is not None:
                epoch_dcsr_shape += dcsr_info["l_shape"].item()
                epoch_dcsr_decor += dcsr_info["l_decor"].item()
            if cfg.method == "vicreg":
                epoch_vicreg_var += ssl_info["var_loss"]
                epoch_vicreg_cov += ssl_info["cov_loss"]
            n_batches += 1
            global_step += 1

            # Per-batch TensorBoard logging.
            if batch_idx % cfg.log_interval == 0:
                writer.add_scalar("ssl/batch_total_loss", total_loss.item(), global_step)
                writer.add_scalar("ssl/batch_ssl_loss", ssl_loss.item(), global_step)

                # Log method-specific components.
                for key, val in ssl_info.items():
                    writer.add_scalar(f"ssl/{key}", val, global_step)

                if dcsr_info is not None:
                    writer.add_scalar("dcsr/l_shape", dcsr_info["l_shape"].item(), global_step)
                    writer.add_scalar("dcsr/l_decor", dcsr_info["l_decor"].item(), global_step)
                    writer.add_scalar("dcsr/alpha_c", dcsr_info["alpha_c"].item(), global_step)
                    writer.add_scalar("dcsr/d_ema", dcsr_info["d_ema"].item(), global_step)

            # Always log spectral health metrics on projector output.
            if batch_idx % cfg.log_interval == 0:
                with torch.no_grad():
                    # Use projector output from view1 for metrics.
                    z = proj_out1.detach()

                    # Effective rank
                    eff_rank_proj = compute_effective_rank(z)
                    writer.add_scalar("spectral/effective_rank", eff_rank_proj, global_step)

                    # Per-dim std and its minimum
                    per_dim_std = z.std(dim=0)
                    writer.add_scalar("spectral/std_min", per_dim_std.min().item(), global_step)
                    writer.add_scalar("spectral/std_mean", per_dim_std.mean().item(), global_step)

                    # Offdiag ratio: ||offdiag(C)||_F / ||C||_F
                    z_centered = z - z.mean(dim=0)
                    cov_matrix = (z_centered.T @ z_centered) / (z.shape[0] - 1)
                    offdiag_norm = off_diagonal(cov_matrix).pow(2).sum().sqrt()
                    total_norm = cov_matrix.pow(2).sum().sqrt()
                    offdiag_ratio = (offdiag_norm / (total_norm + 1e-8)).item()
                    writer.add_scalar("spectral/offdiag_ratio", offdiag_ratio, global_step)

            postfix = {
                "loss": f"{total_loss.item():.4f}",
                "ssl": f"{ssl_loss.item():.4f}",
            }
            if cfg.method == "vicreg":
                postfix["var"] = f"{ssl_info['var_loss']:.3f}"
                postfix["cov"] = f"{ssl_info['cov_loss']:.3f}"
            if dcsr_info is not None:
                postfix["dcsr_s"] = f"{dcsr_info['l_shape'].item():.4f}"
            pbar.set_postfix(postfix)

        # Epoch-level logging.
        avg_ssl = epoch_ssl_loss / n_batches
        avg_total = epoch_total_loss / n_batches
        avg_dcsr_shape = epoch_dcsr_shape / max(n_batches, 1)
        avg_dcsr_decor = epoch_dcsr_decor / max(n_batches, 1)

        writer.add_scalar("ssl/epoch_ssl_loss", avg_ssl, epoch)
        writer.add_scalar("ssl/epoch_total_loss", avg_total, epoch)
        writer.add_scalar("ssl/lr", scheduler.get_last_lr()[0], epoch)

        if cfg.use_dcsr:
            writer.add_scalar("dcsr/epoch_shape_loss", avg_dcsr_shape, epoch)
            writer.add_scalar("dcsr/epoch_decor_loss", avg_dcsr_decor, epoch)

        if cfg.method == "vicreg":
            avg_var = epoch_vicreg_var / n_batches
            avg_cov = epoch_vicreg_cov / n_batches
            writer.add_scalar("vicreg/epoch_var_loss", avg_var, epoch)
            writer.add_scalar("vicreg/epoch_cov_loss", avg_cov, epoch)

        scheduler.step()

        dcsr_str = ""
        if cfg.use_dcsr:
            dcsr_str = f" | DCSR shape: {avg_dcsr_shape:.4f} decor: {avg_dcsr_decor:.4f}"

        vicreg_str = ""
        if cfg.method == "vicreg":
            avg_var = epoch_vicreg_var / n_batches
            avg_cov = epoch_vicreg_cov / n_batches
            vicreg_str = f" | Var: {avg_var:.4f} Cov: {avg_cov:.4f}"

        print(
            f"Epoch {epoch:3d}/{cfg.epochs} | "
            f"SSL Loss: {avg_ssl:.4f} | "
            f"Total Loss: {avg_total:.4f}{vicreg_str}{dcsr_str} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )

    pretrain_elapsed = time.time() - t_start
    print(f"\nSSL pretraining complete in {pretrain_elapsed:.1f}s")

    # Save backbone weights.
    backbone_path = os.path.join(cfg.output_dir, "backbone.pt")
    torch.save(model.backbone.state_dict(), backbone_path)
    print(f"Backbone saved to {backbone_path}")

    # ---- Linear Probe Evaluation ----
    print("\n" + "=" * 60)
    print("LINEAR PROBE EVALUATION")
    print("=" * 60)

    probe_acc = linear_probe(model.backbone, cfg, device, writer)

    writer.close()

    # ---- Save results ----
    results = {
        "method": cfg.method,
        "dataset": cfg.dataset,
        "backbone": cfg.backbone,
        "use_dcsr": cfg.use_dcsr,
        "dcsr_apply_on": cfg.dcsr_apply_on if cfg.use_dcsr else None,
        "dcsr_gamma_shape": cfg.dcsr_gamma_shape if cfg.use_dcsr else None,
        "dcsr_gamma_decor": cfg.dcsr_gamma_decor if cfg.use_dcsr else None,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "lr": cfg.lr,
        "seed": cfg.seed,
        "probe_top1_accuracy": probe_acc,
        "pretrain_elapsed_seconds": pretrain_elapsed,
    }

    results_path = os.path.join(cfg.output_dir, "results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    mode = cfg.method.upper()
    if cfg.use_dcsr:
        mode += f" + DCSR(shape={cfg.dcsr_gamma_shape}, decor={cfg.dcsr_gamma_decor})"
    print(f"Method:          {mode}")
    print(f"Dataset:         {cfg.dataset}")
    print(f"Backbone:        {cfg.backbone}")
    print(f"SSL Epochs:      {cfg.epochs}")
    print(f"Probe Epochs:    {cfg.probe_epochs}")
    print(f"Probe Top-1 Acc: {100 * probe_acc:.2f}%")
    print(f"Pretrain Time:   {pretrain_elapsed:.1f}s")
    print(f"Output Dir:      {cfg.output_dir}")
    print(f"TensorBoard:     tensorboard --logdir {tb_dir}")
    print("=" * 60)

    return results


# ============================================================================
# Linear Probe
# ============================================================================

@torch.no_grad()
def extract_features(
    backbone: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract frozen backbone features for all samples in the loader.

    Returns:
        features: (N, D) tensor of backbone features.
        labels: (N,) tensor of integer labels.
    """
    backbone.eval()
    all_features = []
    all_labels = []

    for images, labels in tqdm(loader, desc="Extracting features", leave=False):
        images = images.to(device, non_blocking=True)
        features = backbone(images)
        all_features.append(features.cpu())
        all_labels.append(labels)

    return torch.cat(all_features, dim=0), torch.cat(all_labels, dim=0)


def linear_probe(
    backbone: nn.Module,
    cfg: SSLConfig,
    device: torch.device,
    writer: SummaryWriter,
) -> float:
    """Train a linear classifier on frozen backbone features.

    Args:
        backbone: The pretrained backbone (will be frozen).
        cfg: SSLConfig with probe hyperparameters.
        device: Torch device.
        writer: TensorBoard writer for logging.

    Returns:
        Top-1 accuracy on the validation set.
    """
    ds_cfg = SSL_DATASET_CONFIGS[cfg.dataset]
    num_classes = ds_cfg["num_classes"]

    # Build probe data loaders with standard eval transforms.
    probe_train_loader, probe_val_loader = build_probe_dataloaders(cfg)

    # Extract frozen features.
    print("Extracting train features...")
    train_features, train_labels = extract_features(backbone, probe_train_loader, device)
    print(f"  Train features: {train_features.shape}")

    print("Extracting val features...")
    val_features, val_labels = extract_features(backbone, probe_val_loader, device)
    print(f"  Val features: {val_features.shape}")

    feature_dim = train_features.shape[1]

    # Linear classifier.
    classifier = nn.Linear(feature_dim, num_classes).to(device)
    optimizer = SGD(classifier.parameters(), lr=cfg.probe_lr, momentum=0.9, weight_decay=0.0)
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.probe_epochs)

    # Move features to device for training.
    train_features = train_features.to(device)
    train_labels = train_labels.to(device)
    val_features = val_features.to(device)
    val_labels = val_labels.to(device)

    # Normalize features (standard practice for linear probe).
    train_mean = train_features.mean(dim=0)
    train_std = train_features.std(dim=0) + 1e-6
    train_features = (train_features - train_mean) / train_std
    val_features = (val_features - train_mean) / train_std

    best_acc = 0.0
    n_train = train_features.shape[0]
    probe_batch_size = min(cfg.batch_size, n_train)

    print(f"\nTraining linear probe for {cfg.probe_epochs} epochs...")
    for epoch in range(1, cfg.probe_epochs + 1):
        classifier.train()

        # Shuffle training data.
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        n_batches = 0

        for start in range(0, n_train, probe_batch_size):
            end = min(start + probe_batch_size, n_train)
            idx = perm[start:end]
            feat_batch = train_features[idx]
            label_batch = train_labels[idx]

            logits = classifier(feat_batch)
            loss = F.cross_entropy(logits, label_batch)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        scheduler.step()

        # Evaluate on validation set.
        classifier.eval()
        with torch.no_grad():
            val_logits = classifier(val_features)
            val_preds = val_logits.argmax(dim=1)
            val_acc = (val_preds == val_labels).float().mean().item()

        avg_loss = epoch_loss / n_batches
        writer.add_scalar("probe/train_loss", avg_loss, epoch)
        writer.add_scalar("probe/val_accuracy", val_acc, epoch)

        if val_acc > best_acc:
            best_acc = val_acc

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"  Probe Epoch {epoch:3d}/{cfg.probe_epochs} | "
                f"Loss: {avg_loss:.4f} | Val Acc: {100 * val_acc:.2f}%"
            )

    print(f"\nBest linear probe accuracy: {100 * best_acc:.2f}%")
    return best_acc


# ============================================================================
# Main
# ============================================================================

if __name__ == "__main__":
    cfg = config_from_args()
    train_ssl(cfg)
