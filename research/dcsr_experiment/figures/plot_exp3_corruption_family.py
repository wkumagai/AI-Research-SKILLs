"""Plot EXP-3: Corruption Robustness -- per-family accuracy bar chart.

Main figure for EXP-3. Shows accuracy grouped by corruption family
(Noise, Blur, Weather, Digital) plus Clean and Overall Corrupt Mean,
with one bar per method.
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

# -- Corruption families ---------------------------------------------------
FAMILIES = {
    "Noise":   ["gaussian_noise", "shot_noise", "impulse_noise"],
    "Blur":    ["defocus_blur", "glass_blur", "motion_blur", "zoom_blur"],
    "Weather": ["snow", "frost", "fog", "brightness"],
    "Digital": ["contrast", "elastic_transform", "pixelate",
                "jpeg_compression", "speckle_noise", "saturate",
                "spatter", "gaussian_blur"],
}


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


def family_mean(data: dict, members: list[str]) -> float:
    """Compute mean accuracy across corruption types in a family."""
    values = []
    per_corruption = data.get("per_corruption_mean", {})
    for name in members:
        if name in per_corruption:
            values.append(per_corruption[name])
    if not values:
        return float("nan")
    return sum(values) / len(values)


# -- Load data -------------------------------------------------------------
print("Loading EXP-3 corruption results ...")
all_data: dict[str, dict | None] = {}
for label, _color, dirname in METHODS:
    all_data[dirname] = load_results(dirname)

available = {k: v for k, v in all_data.items() if v is not None}
if not available:
    print("No result files found yet. Exiting without generating figures.")
    sys.exit(0)

# -- Compute per-family and summary values ---------------------------------
group_labels = ["Clean"] + list(FAMILIES.keys()) + ["Mean Corrupt"]
n_groups = len(group_labels)

method_values: dict[str, list[float]] = {}
for label, _color, dirname in METHODS:
    data = all_data[dirname]
    if data is None:
        method_values[dirname] = [float("nan")] * n_groups
        continue

    clean = data.get("clean_acc", float("nan"))
    fam_means = [family_mean(data, members) for members in FAMILIES.values()]
    overall = data.get("overall_corrupt_acc", float("nan"))
    method_values[dirname] = [clean] + fam_means + [overall]

# -- Plot ------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(11, 5.5), dpi=150)

x = np.arange(n_groups)
n_methods = len(METHODS)
bar_width = 0.8 / n_methods

for i, (label, color, dirname) in enumerate(METHODS):
    vals = method_values[dirname]
    # Convert accuracy fractions (0-1) to percentages if values are <= 1
    if all(v <= 1.0 for v in vals if not np.isnan(v)):
        vals = [v * 100 for v in vals]
    offset = (i - (n_methods - 1) / 2) * bar_width
    bars = ax.bar(
        x + offset, vals, bar_width,
        label=label, color=color, edgecolor="white", linewidth=0.5,
    )
    # Value labels on top
    for bar in bars:
        h = bar.get_height()
        if not np.isnan(h):
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3), textcoords="offset points",
                ha="center", va="bottom", fontsize=7,
            )

ax.set_xticks(x)
ax.set_xticklabels(group_labels, fontsize=11)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_title(
    "EXP-3: Corruption Robustness by Family (CIFAR-100-C, ViT-tiny)",
    fontsize=13, fontweight="bold",
)
ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.4, axis="y")

fig.tight_layout()

# -- Save ------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
png_path = OUT_DIR / "exp3_corruption_family.png"
pdf_path = OUT_DIR / "exp3_corruption_family.pdf"
fig.savefig(png_path, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
print(f"Saved PNG: {png_path}")
print(f"Saved PDF: {pdf_path}")
plt.close(fig)
