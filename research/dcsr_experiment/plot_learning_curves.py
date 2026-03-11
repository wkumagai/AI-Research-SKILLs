#!/usr/bin/env python3
"""Generate learning curve figures from TensorBoard logs for the DCSR v2 paper.

Produces three publication-quality figures:
  fig1_main_comparison.png   -- CIFAR-100, ViT-tiny, 30 epochs (4 methods)
  fig2_cross_architecture.png -- CIFAR-100, ViT-tiny vs ResNet-18, 10 epochs
  fig3_low_data.png          -- CIFAR-100, ViT-tiny, 10% data, 10 epochs
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE = os.path.dirname(os.path.abspath(__file__))
OUTPUTS = os.path.join(BASE, "outputs")
FIGDIR = "/tmp/dcsr-v2-validation/figures"
os.makedirs(FIGDIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Style constants
# ---------------------------------------------------------------------------
plt.style.use("seaborn-v0_8-paper")

LABEL_FONTSIZE = 12
TICK_FONTSIZE = 10
TITLE_FONTSIZE = 13
LEGEND_FONTSIZE = 9
DPI = 300

# Shared colour / line-style definitions
STYLE_BASELINE = dict(color="gray", linestyle="--", linewidth=1.5, marker="o", markersize=3)
STYLE_DECOV = dict(color="#1f77b4", linestyle="-", linewidth=1.5, marker="s", markersize=3)
STYLE_VCREG = dict(color="#2ca02c", linestyle="-", linewidth=1.5, marker="^", markersize=3)
STYLE_DCSR_V2 = dict(color="#d62728", linestyle="-", linewidth=2.5, marker="D", markersize=4)
STYLE_STEIN = dict(color="#ff7f0e", linestyle="--", linewidth=1.5, marker="v", markersize=3)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_scalar(logdir, tag="val/accuracy"):
    """Read a scalar time series from TensorBoard event files.

    Returns (steps, values) where values are in percent (0-100).
    """
    ea = EventAccumulator(logdir)
    ea.Reload()
    available = ea.Tags().get("scalars", [])
    if tag not in available:
        print(f"  WARNING: tag '{tag}' not found in {logdir}")
        print(f"  Available: {available}")
        return [], []
    events = ea.Scalars(tag)
    steps = [e.step for e in events]
    values = [e.value * 100.0 for e in events]  # fraction -> percent
    return steps, values


def tb_path(*parts):
    """Build a tensorboard log directory path under OUTPUTS."""
    return os.path.join(OUTPUTS, *parts, "tensorboard")


def _label_with_final(label, values):
    """Append final accuracy value to label for legend."""
    if values:
        return f"{label} ({values[-1]:.1f}%)"
    return label


def _finish_axes(ax, xlabel="Epoch", ylabel="Val Accuracy (%)", title=None):
    """Apply consistent formatting to an axes object."""
    ax.set_xlabel(xlabel, fontsize=LABEL_FONTSIZE)
    ax.set_ylabel(ylabel, fontsize=LABEL_FONTSIZE)
    if title:
        ax.set_title(title, fontsize=TITLE_FONTSIZE)
    ax.tick_params(labelsize=TICK_FONTSIZE)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=LEGEND_FONTSIZE, loc="lower right")


# ---------------------------------------------------------------------------
# Figure 1: Main comparison (CIFAR-100, ViT-tiny, 30 epochs)
# ---------------------------------------------------------------------------
def figure1():
    print("Generating Figure 1: Main comparison ...")
    fig, ax = plt.subplots(figsize=(8, 5))

    data = {
        "Baseline": (tb_path("quick_unified", "baseline"), STYLE_BASELINE),
        "DeCov": (tb_path("quick_unified", "decov"), STYLE_DECOV),
        "DCSR v2": (tb_path("quick_unified", "v2_dual"), STYLE_DCSR_V2),
        "Stein unified": (tb_path("quick_unified", "v3_stein"), STYLE_STEIN),
    }

    for label, (logdir, style) in data.items():
        steps, vals = read_scalar(logdir)
        if steps:
            ax.plot(steps, vals, label=_label_with_final(label, vals), **style)

    _finish_axes(ax, title="Validation Accuracy: CIFAR-100, ViT-tiny, 30 epochs")

    fig.tight_layout()
    outpath = os.path.join(FIGDIR, "fig1_main_comparison.png")
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Figure 2: Cross-architecture (CIFAR-100, 10 epochs)
# ---------------------------------------------------------------------------
def figure2():
    print("Generating Figure 2: Cross-architecture comparison ...")
    fig, (ax_vit, ax_resnet) = plt.subplots(1, 2, figsize=(14, 5))

    architectures = {
        "ViT-tiny, CIFAR-100": ("vit_tiny_patch16_224", ax_vit),
        "ResNet-18, CIFAR-100": ("resnet18", ax_resnet),
    }

    methods = [
        ("Baseline", "baseline", STYLE_BASELINE),
        ("DeCov", "decov", STYLE_DECOV),
        ("VCReg", "vcreg", STYLE_VCREG),
        ("DCSR v2", "dcsr_v2", STYLE_DCSR_V2),
    ]

    for subplot_title, (arch_prefix, ax) in architectures.items():
        for label, method_key, style in methods:
            logdir = tb_path("multi_arch", f"{arch_prefix}_cifar100_{method_key}_frac1.0")
            steps, vals = read_scalar(logdir)
            if steps:
                ax.plot(steps, vals, label=_label_with_final(label, vals), **style)
        _finish_axes(ax, title=subplot_title)

    fig.tight_layout()
    outpath = os.path.join(FIGDIR, "fig2_cross_architecture.png")
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Figure 3: Low-data regime (CIFAR-100, ViT-tiny, 10% data, 10 epochs)
# ---------------------------------------------------------------------------
def figure3():
    print("Generating Figure 3: Low-data regime ...")
    fig, ax = plt.subplots(figsize=(8, 5))

    methods = [
        ("Baseline", "baseline", STYLE_BASELINE),
        ("DeCov", "decov", STYLE_DECOV),
        ("VCReg", "vcreg", STYLE_VCREG),
        ("DCSR v2", "dcsr_v2", STYLE_DCSR_V2),
    ]

    for label, method_key, style in methods:
        logdir = tb_path("multi_arch", f"vit_tiny_patch16_224_cifar100_{method_key}_frac0.1")
        steps, vals = read_scalar(logdir)
        if steps:
            ax.plot(steps, vals, label=_label_with_final(label, vals), **style)

    _finish_axes(ax, title="Low-Data Regime: CIFAR-100, ViT-tiny, 10% data, 10 epochs")

    fig.tight_layout()
    outpath = os.path.join(FIGDIR, "fig3_low_data.png")
    fig.savefig(outpath, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {outpath}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print(f"Output directory: {FIGDIR}")
    print(f"Reading logs from: {OUTPUTS}\n")
    figure1()
    print()
    figure2()
    print()
    figure3()
    print(f"\nDone. All figures saved to {FIGDIR}/")


if __name__ == "__main__":
    main()
