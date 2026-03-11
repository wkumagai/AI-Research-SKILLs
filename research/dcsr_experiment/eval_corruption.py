"""Evaluate a trained model on CIFAR-100-C common corruptions.

Loads a checkpoint trained on clean CIFAR-100 and evaluates it on all
19 standard corruption types at 5 severity levels from CIFAR-100-C.

Usage:
    python eval_corruption.py \
        --model_name vit_tiny_patch16_224 \
        --checkpoint_path results/exp3_corruption/vit_tiny/baseline/seed_0/best_model.pt \
        --dataset cifar100 \
        --batch_size 256 \
        --output_dir results/exp3_corruption/vit_tiny/baseline/seed_0/
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, transforms
from tqdm import tqdm

import timm

# ---------------------------------------------------------------------------
# Ensure the src package is importable when running from dcsr_experiment/.
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

# Ensure print output is not buffered when redirected.
import functools
print = functools.partial(print, flush=True)


# ============================================================================
# Constants
# ============================================================================

# Standard 19 CIFAR-100-C corruption types.
CORRUPTIONS = [
    # Noise
    "gaussian_noise", "shot_noise", "impulse_noise",
    # Blur
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    # Weather
    "snow", "frost", "fog", "brightness",
    # Digital
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
    # Extra (may not all be present in every CIFAR-100-C release)
    "speckle_noise", "gaussian_blur", "spatter", "saturate",
]

# Dataset normalization stats (must match train.py).
DATASET_CONFIGS = {
    "cifar100": {
        "num_classes": 100,
        "mean": (0.5071, 0.4867, 0.4408),
        "std": (0.2675, 0.2565, 0.2761),
    },
    "cifar10": {
        "num_classes": 10,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
    },
}

CIFAR100C_URL = "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar.gz"
CIFAR100C_DIR_NAME = "CIFAR-100-C"

# Number of test images per severity level in CIFAR-100-C.
IMAGES_PER_SEVERITY = 10000
NUM_SEVERITIES = 5


# ============================================================================
# Data loading
# ============================================================================

def download_cifar100c(data_dir: str) -> str:
    """Download and extract CIFAR-100-C if not already present.

    Returns the path to the extracted CIFAR-100-C directory.
    """
    c100c_dir = os.path.join(data_dir, CIFAR100C_DIR_NAME)
    if os.path.isdir(c100c_dir):
        # Check if it has at least the labels file.
        labels_path = os.path.join(c100c_dir, "labels.npy")
        if os.path.isfile(labels_path):
            print(f"CIFAR-100-C already exists at {c100c_dir}")
            return c100c_dir

    os.makedirs(data_dir, exist_ok=True)
    tar_path = os.path.join(data_dir, "CIFAR-100-C.tar.gz")

    if not os.path.isfile(tar_path):
        print(f"Downloading CIFAR-100-C from {CIFAR100C_URL} ...")
        print("  This is ~2.8 GB and may take a while.")
        urllib.request.urlretrieve(CIFAR100C_URL, tar_path)
        print(f"  Download complete: {tar_path}")
    else:
        print(f"Tarball already exists: {tar_path}")

    print(f"Extracting CIFAR-100-C to {data_dir} ...")
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(path=data_dir)
    print(f"  Extraction complete: {c100c_dir}")

    return c100c_dir


def get_device() -> torch.device:
    """Select the best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(model_name: str, num_classes: int, device: torch.device) -> nn.Module:
    """Create a timm model matching train.py configuration."""
    model = timm.create_model(
        model_name, pretrained=False, num_classes=num_classes,
    )
    model = model.to(device)
    return model


def load_checkpoint(model: nn.Module, checkpoint_path: str, device: torch.device) -> None:
    """Load a state_dict checkpoint into the model."""
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    print(f"Loaded checkpoint: {checkpoint_path}")


def make_corruption_loader(
    images_np: np.ndarray,
    labels_np: np.ndarray,
    mean: tuple[float, ...],
    std: tuple[float, ...],
    batch_size: int,
    num_workers: int = 0,
) -> DataLoader:
    """Pre-resize a severity chunk (10k images) using batched torch ops.

    Steps:
      1. Convert (N, 32, 32, 3) uint8 numpy -> (N, 3, 32, 32) float32 tensor.
      2. Resize 32->224 in GPU-friendly sub-batches of 500 with
         ``transforms.Resize(224, antialias=True)``.
      3. Normalize the entire tensor in-place.
      4. Wrap in a TensorDataset / DataLoader (data already in memory).

    At 10k images x 224x224x3 float32 this uses ~1.2 GB per call, which is
    acceptable on the 251 GB RunPod instance.
    """
    # (N, 32, 32, 3) uint8 -> (N, 3, 32, 32) float32 in [0, 1].
    tensor = torch.from_numpy(images_np).permute(0, 3, 1, 2).float().div_(255.0)

    # Resize in sub-batches to keep peak memory bounded.
    resize_fn = transforms.Resize(224, antialias=True)
    RESIZE_BATCH = 500
    chunks = []
    for i in range(0, tensor.size(0), RESIZE_BATCH):
        chunks.append(resize_fn(tensor[i : i + RESIZE_BATCH]))
    tensor = torch.cat(chunks, dim=0)
    del chunks

    # Normalize: tensor is (N, 3, 224, 224).
    mean_t = torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1)
    tensor.sub_(mean_t).div_(std_t)

    labels_tensor = torch.from_numpy(labels_np).long()

    dataset = TensorDataset(tensor, labels_tensor)
    pin = torch.cuda.is_available()
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    return loader


# ============================================================================
# Evaluation
# ============================================================================

@torch.no_grad()
def evaluate_accuracy(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> float:
    """Compute top-1 accuracy on a DataLoader."""
    model.eval()
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        _, predicted = logits.max(dim=1)
        correct += predicted.eq(labels).sum().item()
        total += labels.size(0)

    return correct / total if total > 0 else 0.0


def evaluate_clean_test(
    model: nn.Module,
    dataset_name: str,
    data_dir: str,
    batch_size: int,
    device: torch.device,
    num_workers: int = 4,
) -> float:
    """Evaluate on the clean test set (standard CIFAR-100 test)."""
    ds_cfg = DATASET_CONFIGS[dataset_name]
    mean, std = ds_cfg["mean"], ds_cfg["std"]

    val_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    if dataset_name == "cifar100":
        test_dataset = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=val_transform)
    elif dataset_name == "cifar10":
        test_dataset = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=val_transform)
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    pin = torch.cuda.is_available()
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )

    return evaluate_accuracy(model, test_loader, device)


def evaluate_all_corruptions(
    model: nn.Module,
    c100c_dir: str,
    dataset_name: str,
    batch_size: int,
    device: torch.device,
    num_workers: int = 4,
) -> dict:
    """Evaluate on all available corruption types and severities.

    Returns a dict with per-corruption, per-severity accuracies.
    """
    ds_cfg = DATASET_CONFIGS[dataset_name]
    mean, std = ds_cfg["mean"], ds_cfg["std"]

    # Load labels (shared across all corruptions).
    labels_path = os.path.join(c100c_dir, "labels.npy")
    if not os.path.isfile(labels_path):
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    all_labels = np.load(labels_path)
    # all_labels shape: (50000,) = 5 severities x 10000 images.

    corruption_results: dict[str, dict[str, float]] = {}
    available_corruptions: list[str] = []

    for corruption in CORRUPTIONS:
        corruption_file = os.path.join(c100c_dir, f"{corruption}.npy")
        if not os.path.isfile(corruption_file):
            print(f"  Skipping {corruption} (file not found)")
            continue

        available_corruptions.append(corruption)
        print(f"  Evaluating: {corruption}")
        # Memory-map the file to avoid loading all 50k images into RAM.
        all_images = np.load(corruption_file, mmap_mode="r")

        severity_results: dict[str, float] = {}
        for severity in range(1, NUM_SEVERITIES + 1):
            start_idx = (severity - 1) * IMAGES_PER_SEVERITY
            end_idx = severity * IMAGES_PER_SEVERITY

            # Copy only this severity's slice into memory.
            images = np.array(all_images[start_idx:end_idx])
            labels = all_labels[start_idx:end_idx]

            loader = make_corruption_loader(
                images, labels, mean, std, batch_size, num_workers,
            )
            acc = evaluate_accuracy(model, loader, device)
            severity_results[str(severity)] = round(acc, 6)
            del images, loader  # Free memory immediately.

        del all_images  # Release mmap.
        corruption_results[corruption] = severity_results
        avg_acc = np.mean(list(severity_results.values()))
        print(f"    Mean acc: {100 * avg_acc:.2f}%")

    return corruption_results


# ============================================================================
# Results aggregation
# ============================================================================

def aggregate_results(
    clean_acc: float,
    corruption_results: dict[str, dict[str, float]],
) -> dict:
    """Compute aggregate corruption robustness metrics.

    Returns a dict containing:
        - clean_acc
        - corruption_results (per corruption x severity)
        - per_severity_mean (mean accuracy at each severity)
        - per_corruption_mean (mean accuracy across severities for each corruption)
        - overall_corrupt_acc (mean of all corruption accuracies)
        - corruption_drop (clean_acc - overall_corrupt_acc)
        - relative_corruption_drop ((clean_acc - overall_corrupt_acc) / clean_acc)
    """
    if not corruption_results:
        return {
            "clean_acc": round(clean_acc, 6),
            "corruption_results": {},
            "per_severity_mean": {},
            "per_corruption_mean": {},
            "overall_corrupt_acc": 0.0,
            "corruption_drop": clean_acc,
            "relative_corruption_drop": 1.0,
        }

    # Per-severity mean (across all corruptions).
    per_severity_mean: dict[str, float] = {}
    for sev in range(1, NUM_SEVERITIES + 1):
        sev_key = str(sev)
        accs = [
            corruption_results[c][sev_key]
            for c in corruption_results
            if sev_key in corruption_results[c]
        ]
        per_severity_mean[sev_key] = round(float(np.mean(accs)), 6) if accs else 0.0

    # Per-corruption mean (across severities).
    per_corruption_mean: dict[str, float] = {}
    for corruption, sev_accs in corruption_results.items():
        per_corruption_mean[corruption] = round(float(np.mean(list(sev_accs.values()))), 6)

    # Overall corrupt accuracy.
    all_accs = []
    for sev_accs in corruption_results.values():
        all_accs.extend(sev_accs.values())
    overall_corrupt_acc = float(np.mean(all_accs)) if all_accs else 0.0

    # Corruption drop metrics.
    corruption_drop = clean_acc - overall_corrupt_acc
    relative_corruption_drop = corruption_drop / clean_acc if clean_acc > 0 else 0.0

    return {
        "clean_acc": round(clean_acc, 6),
        "corruption_results": corruption_results,
        "per_severity_mean": per_severity_mean,
        "per_corruption_mean": per_corruption_mean,
        "overall_corrupt_acc": round(overall_corrupt_acc, 6),
        "corruption_drop": round(corruption_drop, 6),
        "relative_corruption_drop": round(relative_corruption_drop, 6),
    }


# ============================================================================
# CLI
# ============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model on CIFAR-100-C corruptions."
    )
    parser.add_argument(
        "--model_name", type=str, default="vit_tiny_patch16_224",
        help="timm model name (must match the trained model).",
    )
    parser.add_argument(
        "--checkpoint_path", type=str, required=True,
        help="Path to the trained model checkpoint (state_dict .pt file).",
    )
    parser.add_argument(
        "--dataset", type=str, default="cifar100",
        choices=list(DATASET_CONFIGS.keys()),
        help="Dataset name (determines num_classes and normalization stats).",
    )
    parser.add_argument(
        "--data_dir", type=str, default="./data",
        help="Root directory for datasets (CIFAR-100, CIFAR-100-C).",
    )
    parser.add_argument(
        "--batch_size", type=int, default=256,
        help="Batch size for evaluation.",
    )
    parser.add_argument(
        "--num_workers", type=int, default=4,
        help="Number of data loading workers.",
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Directory to save corruption_results.json.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 60)
    print("CIFAR-100-C CORRUPTION EVALUATION")
    print("=" * 60)
    print(f"Model:      {args.model_name}")
    print(f"Checkpoint: {args.checkpoint_path}")
    print(f"Dataset:    {args.dataset}")
    print(f"Data dir:   {args.data_dir}")
    print(f"Batch size: {args.batch_size}")
    print(f"Output dir: {args.output_dir}")
    print()

    device = get_device()
    print(f"Device: {device}")

    # Build model and load checkpoint.
    ds_cfg = DATASET_CONFIGS[args.dataset]
    num_classes = ds_cfg["num_classes"]
    model = build_model(args.model_name, num_classes, device)
    load_checkpoint(model, args.checkpoint_path, device)

    # Evaluate on clean test set.
    print("\nEvaluating on clean test set...")
    clean_acc = evaluate_clean_test(
        model, args.dataset, args.data_dir, args.batch_size, device, args.num_workers,
    )
    print(f"Clean test accuracy: {100 * clean_acc:.2f}%")

    # Download/verify CIFAR-100-C.
    print("\nPreparing CIFAR-100-C data...")
    c100c_dir = download_cifar100c(args.data_dir)

    # Evaluate on all corruptions.
    print("\nEvaluating on corruptions...")
    t_start = time.time()
    corruption_results = evaluate_all_corruptions(
        model, c100c_dir, args.dataset, args.batch_size, device, args.num_workers,
    )
    elapsed = time.time() - t_start

    # Aggregate and save results.
    results = aggregate_results(clean_acc, corruption_results)
    results["eval_time_seconds"] = round(elapsed, 1)
    results["model_name"] = args.model_name
    results["checkpoint_path"] = args.checkpoint_path

    os.makedirs(args.output_dir, exist_ok=True)
    output_path = os.path.join(args.output_dir, "corruption_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")

    # Print summary.
    print("\n" + "=" * 60)
    print("CORRUPTION EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Clean accuracy:           {100 * results['clean_acc']:.2f}%")
    print(f"Overall corrupt accuracy: {100 * results['overall_corrupt_acc']:.2f}%")
    print(f"Corruption drop:          {100 * results['corruption_drop']:.2f}%")
    print(f"Relative corruption drop: {100 * results['relative_corruption_drop']:.1f}%")
    print()
    print("Per-severity mean accuracy:")
    for sev, acc in results["per_severity_mean"].items():
        print(f"  Severity {sev}: {100 * acc:.2f}%")
    print()
    print("Per-corruption mean accuracy:")
    for corr, acc in sorted(results["per_corruption_mean"].items(), key=lambda x: x[1]):
        print(f"  {corr:25s}: {100 * acc:.2f}%")
    print(f"\nEvaluation time: {elapsed:.1f}s")
    print("=" * 60)


if __name__ == "__main__":
    main()
