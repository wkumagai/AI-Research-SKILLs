#!/usr/bin/env python3
"""
Plot validation accuracy learning curves from TensorBoard event files
for the DCSR distance-ablation experiments (paper30 runs).

Produces two publication-quality figures:
  - Figure 4: Distance Ablation — Local vs Unified (30 epochs)
  - Figure 5: Unified Gaussian-KL (10 epochs)

Usage:
    python plot_kl_curves.py
"""

import os
import pathlib

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BASE_DIR = pathlib.Path(__file__).resolve().parent
TB_ROOT = BASE_DIR / "outputs" / "paper30"
OUT_DIR = pathlib.Path("/tmp/dcsr-v2-validation/figures")

VAL_ACC_TAG = "val/accuracy"

# Condition name -> subdirectory under TB_ROOT
CONDITIONS = {
    "baseline":         "baseline",
    "decov":            "decov",
    "v2_dual_mse":      "v2_dual_mse",
    "v2_dual_kleig":    "v2_dual_kleig",
    "gausskl_E10_g1e-3": "gausskl_E10_g1e-3",
    "gausskl_E10_g3e-4": "gausskl_E10_g3e-4",
    "gausskl_E10_g1e-4": "gausskl_E10_g1e-4",
    "gausskl_E30_g1e-4": "gausskl_E30_g1e-4",
    "gausskl_E30_g3e-4": "gausskl_E30_g3e-4",
    "gausskl_E30_g1e-3": "gausskl_E30_g1e-3",
    "stein_diag_best":  "stein_diag_best",
}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_val_accuracy(condition_dir: str) -> tuple[list[int], list[float]]:
    """Load per-epoch validation accuracy from a TensorBoard log directory.

    Returns (epochs, accuracies_percent).
    """
    tb_path = str(TB_ROOT / condition_dir / "tensorboard")
    ea = EventAccumulator(tb_path)
    ea.Reload()

    events = ea.Scalars(VAL_ACC_TAG)
    epochs = [e.step for e in events]
    accs = [e.value * 100.0 for e in events]  # convert to percent
    return epochs, accs


def load_all() -> dict[str, tuple[list[int], list[float]]]:
    """Load val accuracy curves for every condition."""
    data = {}
    for name, subdir in CONDITIONS.items():
        epochs, accs = load_val_accuracy(subdir)
        data[name] = (epochs, accs)
        print(f"  Loaded {name}: {len(epochs)} epochs, "
              f"final acc = {accs[-1]:.2f}%")
    return data


# ---------------------------------------------------------------------------
# Shared style helpers
# ---------------------------------------------------------------------------

def apply_pub_style(ax: plt.Axes, xlabel: str, ylabel: str, title: str):
    """Apply clean, publication-quality styling to an axes."""
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_ylabel(ylabel, fontsize=13)
    ax.set_title(title, fontsize=14, pad=10)
    ax.tick_params(labelsize=12)
    ax.grid(True, linewidth=0.4, alpha=0.6)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))


# ---------------------------------------------------------------------------
# Figure 4 — Distance Ablation: Local vs Unified (30 epochs)
# ---------------------------------------------------------------------------

def plot_fig4(data: dict):
    """30-epoch distance ablation comparing local and unified methods."""

    fig, ax = plt.subplots(figsize=(10, 6))

    # Color palette -- distinguishable and print-friendly
    c_mse     = "#1f77b4"   # blue
    c_decov   = "#ff7f0e"   # orange
    c_stein   = "#2ca02c"   # green
    c_kleig   = "#9467bd"   # purple
    c_gkl_1e4 = "#d62728"   # red
    c_gkl_3e4 = "#e377c2"   # pink
    c_gkl_1e3 = "#8c564b"   # brown
    c_base    = "black"

    # --- Local / element-wise methods (solid / dashed) ---

    epochs, accs = data["v2_dual_mse"]
    ax.plot(epochs, accs, linewidth=2.5, color=c_mse, linestyle="-",
            label=f"v2 dual (MSE) [{accs[-1]:.1f}%]")

    epochs, accs = data["decov"]
    ax.plot(epochs, accs, linewidth=1.8, color=c_decov, linestyle="--",
            label=f"DeCov [{accs[-1]:.1f}%]")

    epochs, accs = data["stein_diag_best"]
    ax.plot(epochs, accs, linewidth=1.8, color=c_stein, linestyle="-",
            label=f"Stein-diag best [{accs[-1]:.1f}%]")

    epochs, accs = data["v2_dual_kleig"]
    ax.plot(epochs, accs, linewidth=1.8, color=c_kleig, linestyle="-",
            label=f"v2 dual (KL-eig) [{accs[-1]:.1f}%]")

    # --- Unified / Gaussian-KL methods (dotted) ---

    epochs, accs = data["gausskl_E30_g1e-4"]
    ax.plot(epochs, accs, linewidth=1.8, color=c_gkl_1e4, linestyle=":",
            label=f"Gauss-KL \u03b3=1e-4 [{accs[-1]:.1f}%]")

    epochs, accs = data["gausskl_E30_g3e-4"]
    ax.plot(epochs, accs, linewidth=1.8, color=c_gkl_3e4, linestyle=":",
            label=f"Gauss-KL \u03b3=3e-4 [{accs[-1]:.1f}%]")

    epochs, accs = data["gausskl_E30_g1e-3"]
    ax.plot(epochs, accs, linewidth=1.8, color=c_gkl_1e3, linestyle=":",
            label=f"Gauss-KL \u03b3=1e-3 [{accs[-1]:.1f}%]")

    # --- Baseline ---

    epochs, accs = data["baseline"]
    ax.plot(epochs, accs, linewidth=1.2, color=c_base, linestyle="--",
            label=f"Baseline [{accs[-1]:.1f}%]")

    apply_pub_style(
        ax,
        xlabel="Epoch",
        ylabel="Val Accuracy (%)",
        title="Distance Ablation: Local vs Unified "
              "(CIFAR-100, ViT-tiny, 30 epochs)",
    )

    ax.legend(fontsize=10.5, loc="lower right", framealpha=0.9)
    fig.tight_layout()

    out_path = OUT_DIR / "fig4_distance_30ep.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Figure 5 — Unified Gaussian-KL (10 epochs)
# ---------------------------------------------------------------------------

def plot_fig5(data: dict):
    """10-epoch Gaussian-KL gamma sweep showing convergence."""

    fig, ax = plt.subplots(figsize=(8, 5))

    c_1e3 = "#d62728"   # red
    c_3e4 = "#ff7f0e"   # orange
    c_1e4 = "#1f77b4"   # blue

    epochs, accs = data["gausskl_E10_g1e-3"]
    ax.plot(epochs, accs, linewidth=2.0, color=c_1e3, marker="o",
            markersize=5, label=f"Gauss-KL \u03b3=1e-3 [{accs[-1]:.1f}%]")

    epochs, accs = data["gausskl_E10_g3e-4"]
    ax.plot(epochs, accs, linewidth=2.0, color=c_3e4, marker="s",
            markersize=5, label=f"Gauss-KL \u03b3=3e-4 [{accs[-1]:.1f}%]")

    epochs, accs = data["gausskl_E10_g1e-4"]
    ax.plot(epochs, accs, linewidth=2.0, color=c_1e4, marker="^",
            markersize=5, label=f"Gauss-KL \u03b3=1e-4 [{accs[-1]:.1f}%]")

    apply_pub_style(
        ax,
        xlabel="Epoch",
        ylabel="Val Accuracy (%)",
        title="Unified Gaussian-KL (CIFAR-100, ViT-tiny, 10 epochs)",
    )

    ax.legend(fontsize=11, loc="lower right", framealpha=0.9)
    fig.tight_layout()

    out_path = OUT_DIR / "fig5_distance_10ep.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading TensorBoard data ...")
    data = load_all()
    print()

    print("Plotting Figure 4 ...")
    plot_fig4(data)

    print("Plotting Figure 5 ...")
    plot_fig5(data)

    print("\nDone. Figures saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
