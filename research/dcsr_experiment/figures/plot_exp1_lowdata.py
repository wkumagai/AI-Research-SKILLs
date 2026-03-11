"""Plot EXP-1: Low-Data Label Efficiency results (seed 0, best_val_acc %)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Data ──────────────────────────────────────────────────────────────────────
fractions = [1, 2, 5, 10, 20]

baseline = [5.06, 7.94, 12.18, 16.22, 22.70]
decov    = [6.18, 9.30, 13.34, 17.42, 26.20]
vcreg    = [5.96, 9.30, 13.86, 18.36, 26.10]
dcsr_v2  = [6.60, 10.94, 15.22, 21.80, 30.02]

# ── Style ─────────────────────────────────────────────────────────────────────
plt.style.use("seaborn-v0_8-whitegrid")
fig, ax = plt.subplots(figsize=(8, 5), dpi=150)

# ── Plot lines ────────────────────────────────────────────────────────────────
ax.plot(fractions, baseline, marker="o", color="gray",    linewidth=1.5,
        markersize=7, label="Baseline")
ax.plot(fractions, decov,    marker="s", color="#1f77b4",  linewidth=1.5,
        markersize=7, label="DeCov")
ax.plot(fractions, vcreg,    marker="^", color="#2ca02c",  linewidth=1.5,
        markersize=7, label="VCReg")
ax.plot(fractions, dcsr_v2,  marker="*", color="#d62728",  linewidth=2.5,
        markersize=11, label="DCSR v2")

# ── Axes ──────────────────────────────────────────────────────────────────────
ax.set_xticks(fractions)
ax.set_xlim(0, 22)

ax.set_xlabel("Labeled Fraction (%)", fontsize=12)
ax.set_ylabel("Best Validation Accuracy (%)", fontsize=12)
ax.set_title("EXP-1: Low-Data Label Efficiency (CIFAR-100, ViT-tiny, 30 Epochs)",
             fontsize=13, fontweight="bold")

ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
ax.grid(True, alpha=0.4)

fig.tight_layout()

# ── Save ──────────────────────────────────────────────────────────────────────
out_dir = "/Users/kumacmini/AI-Research-SKILLs/research/dcsr_experiment/figures"
fig.savefig(f"{out_dir}/exp1_lowdata_accuracy.png", bbox_inches="tight")
fig.savefig(f"{out_dir}/exp1_lowdata_accuracy.pdf", bbox_inches="tight")
print(f"Saved PNG: {out_dir}/exp1_lowdata_accuracy.png")
print(f"Saved PDF: {out_dir}/exp1_lowdata_accuracy.pdf")
plt.close(fig)
