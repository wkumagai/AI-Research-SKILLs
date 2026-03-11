#!/usr/bin/env python3
"""Plot learning curves for low-data experiments (Figures 6-9).

Reads val/accuracy from TensorBoard event files under outputs/lowdata_ext/
and produces 4 figures with side-by-side ViT-tiny / ResNet-18 subplots.
"""

import os
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.path.join(BASE_DIR, "outputs", "lowdata_ext")
OUT_DIR = "/tmp/dcsr-v2-validation/figures"
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
METHOD_STYLE = {
    "Baseline": {"color": "gray",   "linewidth": 1.5, "linestyle": "--"},
    "DeCov":    {"color": "blue",   "linewidth": 1.5, "linestyle": "-"},
    "VCReg":    {"color": "orange", "linewidth": 1.5, "linestyle": "-"},
    "DCSR v2":  {"color": "red",    "linewidth": 2.5, "linestyle": "-"},
}

METHOD_SUFFIXES = {
    "Baseline": "baseline",
    "DeCov":    "decov",
    "VCReg":    "vcreg",
    "DCSR v2":  "dcsr_v2",
}

ARCH_LABELS = {
    "vit":      "ViT-tiny",
    "resnet18": "ResNet-18",
}

# ---------------------------------------------------------------------------
# Figure definitions
# ---------------------------------------------------------------------------
FIGURES = [
    {
        "filename": "fig6_lowdata_cifar10_10pct.png",
        "title":    'Low-Data: CIFAR-10, 10% (500 samples)',
        "prefix":   "cifar10_10pct",
    },
    {
        "filename": "fig7_lowdata_stl10_50pct.png",
        "title":    'Low-Data: STL-10, 50% (2,500 samples)',
        "prefix":   "stl10_50pct",
    },
    {
        "filename": "fig8_lowdata_cifar100_5pct.png",
        "title":    'Low-Data: CIFAR-100, 5% (2,500 samples)',
        "prefix":   "cifar100_5pct",
    },
    {
        "filename": "fig9_lowdata_cifar100_10pct.png",
        "title":    'Low-Data: CIFAR-100, 10% (5,000 samples)',
        "prefix":   "cifar100_10pct",
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_val_accuracy(run_dir: str) -> tuple[list[int], list[float]]:
    """Return (steps, values_pct) from a TensorBoard run directory."""
    tb_dir = os.path.join(run_dir, "tensorboard")
    if not os.path.isdir(tb_dir):
        raise FileNotFoundError(f"No tensorboard dir: {tb_dir}")
    ea = EventAccumulator(tb_dir)
    ea.Reload()
    scalars = ea.Scalars("val/accuracy")
    steps = [s.step for s in scalars]
    values = [s.value * 100.0 for s in scalars]  # convert to %
    return steps, values


def plot_figure(fig_def: dict) -> str:
    """Create a single figure with two subplots (ViT-tiny, ResNet-18)."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    fig.suptitle(fig_def["title"], fontsize=14, fontweight="bold", y=1.02)

    for ax_idx, (arch_key, arch_label) in enumerate(ARCH_LABELS.items()):
        ax = axes[ax_idx]
        for method_name, suffix in METHOD_SUFFIXES.items():
            dirname = f"{fig_def['prefix']}_{arch_key}_{suffix}"
            run_dir = os.path.join(DATA_ROOT, dirname)
            try:
                steps, values = read_val_accuracy(run_dir)
            except (FileNotFoundError, KeyError) as e:
                print(f"  WARNING: skipping {dirname}: {e}")
                continue

            final_acc = values[-1] if values else 0.0
            label = f"{method_name} [{final_acc:.1f}%]"
            style = METHOD_STYLE[method_name]
            ax.plot(steps, values, label=label, **style)

        ax.set_title(arch_label, fontsize=12)
        ax.set_xlabel("Epoch", fontsize=11)
        ax.set_xlim(1, 10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9, loc="lower right")
        ax.set_facecolor("white")

    # Shared y-axis label on the left subplot only
    axes[0].set_ylabel("Val Accuracy (%)", fontsize=11)

    fig.tight_layout()
    out_path = os.path.join(OUT_DIR, fig_def["filename"])
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Reading data from: {DATA_ROOT}")
    print(f"Writing figures to: {OUT_DIR}\n")

    for fig_def in FIGURES:
        print(f"Creating {fig_def['filename']} ...")
        path = plot_figure(fig_def)
        size_kb = os.path.getsize(path) / 1024
        print(f"  Saved: {path}  ({size_kb:.1f} KB)\n")

    print("Done. All figures created.")


if __name__ == "__main__":
    main()
