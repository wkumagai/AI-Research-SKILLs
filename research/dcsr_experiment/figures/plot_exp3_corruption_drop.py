"""Plot EXP-3: Relative Corruption Drop per method.

Bar plot showing (clean_acc - mean_corruption_acc) for each method.
Lower values indicate greater corruption robustness.
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# -- Paths -----------------------------------------------------------------
RESULT_ROOT = Path(
    "/Users/kumacmini/AI-Research-SKILLs/research/dcsr_experiment"
    "/results/exp3_corruption/vit_tiny"
)
OUT_DIR = Path(
    "/Users/kumacmini/AI-Research-SKILLs/research/dcsr_experiment/figures"
)

# -- Method definitions (label, color, dir name) ---------------------------
METHODS = [
    ("Baseline", "gray",    "baseline"),
    ("DeCov",    "#1f77b4", "decov"),
    ("VCReg",    "#2ca02c", "vcreg"),
    ("DCSR v2",  "#d62728", "dcsr_v2"),
]


def load_results(method_dir: str) -> dict | None:
    """Load corruption_results.json for a method, returning None on failure."""
    path = RESULT_ROOT / method_dir / "seed_0" / "corruption_results.json"
    if not path.exists():
        print(f"  [SKIP] {path} not found")
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError) as exc:
        print(f"  [WARN] Could not load {path}: {exc}")
        return None


# -- Load data -------------------------------------------------------------
print("Loading EXP-3 corruption results ...")
all_data: dict[str, dict | None] = {}
for label, _color, dirname in METHODS:
    all_data[dirname] = load_results(dirname)

available = {k: v for k, v in all_data.items() if v is not None}
if not available:
    print("No result files found yet. Exiting without generating figures.")
    sys.exit(0)

# -- Compute drops ---------------------------------------------------------
labels_plot: list[str] = []
drops: list[float] = []
colors: list[str] = []

for label, color, dirname in METHODS:
    data = all_data[dirname]
    if data is None:
        continue
    clean = data.get("clean_acc", float("nan"))
    corrupt = data.get("overall_corrupt_acc", float("nan"))
    drop = clean - corrupt
    # Convert fractions to percentage points if needed
    if clean <= 1.0:
        drop *= 100
        clean *= 100
        corrupt *= 100
    labels_plot.append(label)
    drops.append(drop)
    colors.append(color)

if not drops:
    print("No valid drop data to plot. Exiting.")
    sys.exit(0)

# -- Plot ------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(7, 5), dpi=150)

x = np.arange(len(labels_plot))
bar_width = 0.55

bars = ax.bar(x, drops, bar_width, color=colors, edgecolor="white", linewidth=0.5)

# Value labels
for bar in bars:
    h = bar.get_height()
    ax.annotate(
        f"{h:.1f}",
        xy=(bar.get_x() + bar.get_width() / 2, h),
        xytext=(0, 3), textcoords="offset points",
        ha="center", va="bottom", fontsize=10, fontweight="bold",
    )

ax.set_xticks(x)
ax.set_xticklabels(labels_plot, fontsize=11)
ax.set_ylabel("Accuracy Drop (pp)", fontsize=12)
ax.set_title(
    "EXP-3: Corruption Accuracy Drop (CIFAR-100-C, ViT-tiny)\n"
    "Lower = More Robust",
    fontsize=13, fontweight="bold",
)
ax.grid(True, alpha=0.4, axis="y")

# Add a subtle annotation about the metric
ax.text(
    0.98, 0.02,
    "Drop = Clean Acc. - Mean Corrupt Acc.",
    transform=ax.transAxes, ha="right", va="bottom",
    fontsize=8, fontstyle="italic", color="gray",
)

fig.tight_layout()

# -- Save ------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
png_path = OUT_DIR / "exp3_corruption_drop.png"
pdf_path = OUT_DIR / "exp3_corruption_drop.pdf"
fig.savefig(png_path, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
print(f"Saved PNG: {png_path}")
print(f"Saved PDF: {pdf_path}")
plt.close(fig)
