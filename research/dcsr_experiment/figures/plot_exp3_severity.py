"""Plot EXP-3: Accuracy vs Corruption Severity level (1-5).

Line plot with one line per method, showing how performance degrades
as corruption severity increases.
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

# -- Method definitions (label, color, marker, dir name) -------------------
METHODS = [
    ("Baseline", "gray",    "o",  1.5,  7,  "baseline"),
    ("DeCov",    "#1f77b4", "s",  1.5,  7,  "decov"),
    ("VCReg",    "#2ca02c", "^",  1.5,  7,  "vcreg"),
    ("DCSR v2",  "#d62728", "*",  2.5, 11,  "dcsr_v2"),
]

SEVERITY_LEVELS = [1, 2, 3, 4, 5]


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
for label, _c, _m, _lw, _ms, dirname in METHODS:
    all_data[dirname] = load_results(dirname)

available = {k: v for k, v in all_data.items() if v is not None}
if not available:
    print("No result files found yet. Exiting without generating figures.")
    sys.exit(0)

# -- Extract per-severity mean values -------------------------------------
method_severity: dict[str, list[float]] = {}
for label, _c, _m, _lw, _ms, dirname in METHODS:
    data = all_data[dirname]
    if data is None:
        method_severity[dirname] = [float("nan")] * len(SEVERITY_LEVELS)
        continue

    per_sev = data.get("per_severity_mean", {})
    vals = []
    for s in SEVERITY_LEVELS:
        # Keys may be int or str depending on JSON serialization
        v = per_sev.get(str(s), per_sev.get(s, float("nan")))
        vals.append(v)
    method_severity[dirname] = vals

# -- Plot ------------------------------------------------------------------
plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

for label, color, marker, lw, ms, dirname in METHODS:
    vals = method_severity[dirname]
    # Convert fractions to percentages if needed
    if all(v <= 1.0 for v in vals if not np.isnan(v)):
        vals = [v * 100 for v in vals]
    if all(np.isnan(v) for v in vals):
        continue
    ax.plot(
        SEVERITY_LEVELS, vals,
        marker=marker, color=color, linewidth=lw,
        markersize=ms, label=label,
    )

ax.set_xticks(SEVERITY_LEVELS)
ax.set_xlabel("Corruption Severity", fontsize=12)
ax.set_ylabel("Mean Accuracy (%)", fontsize=12)
ax.set_title(
    "EXP-3: Accuracy vs Corruption Severity (CIFAR-100-C, ViT-tiny)",
    fontsize=13, fontweight="bold",
)
ax.legend(loc="upper right", fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.4)

fig.tight_layout()

# -- Save ------------------------------------------------------------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
png_path = OUT_DIR / "exp3_severity.png"
pdf_path = OUT_DIR / "exp3_severity.pdf"
fig.savefig(png_path, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
print(f"Saved PNG: {png_path}")
print(f"Saved PDF: {pdf_path}")
plt.close(fig)
