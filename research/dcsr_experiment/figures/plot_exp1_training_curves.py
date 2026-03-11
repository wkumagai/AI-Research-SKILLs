"""Plot EXP-1: Training curves (val_acc vs epoch) for all fractions and methods."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import os

# ── Configuration ────────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")

BASE_DIR = "/Users/kumacmini/AI-Research-SKILLs/research/dcsr_experiment"
RESULTS_DIR = os.path.join(BASE_DIR, "results", "exp1_lowdata", "vit_tiny")
OUT_DIR = os.path.join(BASE_DIR, "figures")

FRACTIONS = ["1pct", "2pct", "5pct", "10pct", "20pct", "100pct"]
FRACTION_LABELS = ["1%", "2%", "5%", "10%", "20%", "100%"]

METHODS = ["baseline", "decov", "vcreg", "dcsr_v2"]
METHOD_LABELS = {"baseline": "Baseline", "decov": "DeCov",
                 "vcreg": "VCReg", "dcsr_v2": "DCSR v2"}
COLORS = {"baseline": "gray", "decov": "#1f77b4",
          "vcreg": "#2ca02c", "dcsr_v2": "#d62728"}
MARKERS = {"baseline": "o", "decov": "s", "vcreg": "^", "dcsr_v2": "*"}

# ── Create figure ────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10), dpi=150, sharex=True)
axes_flat = axes.flatten()

for idx, (frac, frac_label) in enumerate(zip(FRACTIONS, FRACTION_LABELS)):
    ax = axes_flat[idx]

    for method in METHODS:
        csv_path = os.path.join(RESULTS_DIR, frac, method, "seed_0", "train_log.csv")
        df = pd.read_csv(csv_path)

        lw = 2.5 if method == "dcsr_v2" else 1.5
        ms = 8 if method == "dcsr_v2" else 5

        ax.plot(df["epoch"], df["val_acc"] * 100,
                marker=MARKERS[method], color=COLORS[method],
                linewidth=lw, markersize=ms, markevery=5,
                label=METHOD_LABELS[method])

    ax.set_title(f"Fraction: {frac_label}", fontsize=12, fontweight="bold")
    ax.grid(True, alpha=0.4)

# ── Shared axis labels ───────────────────────────────────────────────────────
for ax in axes[1, :]:
    ax.set_xlabel("Epoch", fontsize=11)
for ax in axes[:, 0]:
    ax.set_ylabel("Validation Accuracy (%)", fontsize=11)

# ── Single legend (from first subplot, placed outside at top) ────────────────
handles, labels = axes_flat[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=11,
           framealpha=0.9, bbox_to_anchor=(0.5, 0.98))

# ── Overall title ────────────────────────────────────────────────────────────
fig.suptitle("EXP-1: Training Curves (CIFAR-100, ViT-tiny, 30 Epochs)",
             fontsize=14, fontweight="bold", y=1.01)

fig.tight_layout(rect=[0, 0, 1, 0.95])

# ── Save ─────────────────────────────────────────────────────────────────────
png_path = os.path.join(OUT_DIR, "exp1_training_curves.png")
pdf_path = os.path.join(OUT_DIR, "exp1_training_curves.pdf")
fig.savefig(png_path, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
print(f"Saved PNG: {png_path}")
print(f"Saved PDF: {pdf_path}")
plt.close(fig)
