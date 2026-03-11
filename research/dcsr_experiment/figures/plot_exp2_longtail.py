"""Plot EXP-2: Long-Tail Class Imbalance results (seed 0, test_acc %)."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

# ── Data ──────────────────────────────────────────────────────────────────────
imbalance_factors = [10, 50, 100]

baseline = [27.07, 19.08, 17.19]
decov    = [33.35, 25.09, 21.82]
vcreg    = [33.57, 25.75, 22.06]
dcsr_v2  = [36.78, 27.64, 23.28]

# Many / Medium / Few-shot breakdown at imbalance factor 100
shot_groups = ["Many-shot", "Medium-shot", "Few-shot"]
imb100_baseline = [36.61, 13.62, 1.45]
imb100_decov    = [43.09, 18.62, 3.85]
imb100_vcreg    = [44.12, 18.97, 3.18]
imb100_dcsr_v2  = [46.36, 19.26, 4.33]

out_dir = "/Users/kumacmini/AI-Research-SKILLs/research/dcsr_experiment/figures"

# ── Style constants (matching EXP-1) ─────────────────────────────────────────
COLOR_BASELINE = "gray"
COLOR_DECOV    = "#1f77b4"
COLOR_VCREG    = "#2ca02c"
COLOR_DCSR     = "#d62728"

# =============================================================================
# Figure 1: Line plot -- Test Accuracy vs Imbalance Factor
# =============================================================================
plt.style.use("seaborn-v0_8-whitegrid")
fig1, ax1 = plt.subplots(figsize=(8, 5), dpi=150)

ax1.plot(imbalance_factors, baseline, marker="o", color=COLOR_BASELINE, linewidth=1.5,
         markersize=7, label="Baseline")
ax1.plot(imbalance_factors, decov,    marker="s", color=COLOR_DECOV,    linewidth=1.5,
         markersize=7, label="DeCov")
ax1.plot(imbalance_factors, vcreg,    marker="^", color=COLOR_VCREG,    linewidth=1.5,
         markersize=7, label="VCReg")
ax1.plot(imbalance_factors, dcsr_v2,  marker="*", color=COLOR_DCSR,     linewidth=2.5,
         markersize=11, label="DCSR v2")

ax1.set_xticks(imbalance_factors)
ax1.set_xlabel("Imbalance Factor", fontsize=12)
ax1.set_ylabel("Test Accuracy (%)", fontsize=12)
ax1.set_title("EXP-2: Long-Tail Class Imbalance (CIFAR-100-LT, ViT-tiny, 30 Epochs)",
              fontsize=13, fontweight="bold")

ax1.legend(loc="upper right", fontsize=10, framealpha=0.9)
ax1.grid(True, alpha=0.4)

fig1.tight_layout()

fig1.savefig(f"{out_dir}/exp2_longtail_accuracy.png", bbox_inches="tight")
fig1.savefig(f"{out_dir}/exp2_longtail_accuracy.pdf", bbox_inches="tight")
print(f"Saved PNG: {out_dir}/exp2_longtail_accuracy.png")
print(f"Saved PDF: {out_dir}/exp2_longtail_accuracy.pdf")
plt.close(fig1)

# =============================================================================
# Figure 2: Grouped bar plot -- Per-Group Accuracy at Imbalance Factor 100
# =============================================================================
fig2, ax2 = plt.subplots(figsize=(9, 5), dpi=150)

x = np.arange(len(shot_groups))
bar_width = 0.18

bars_baseline = ax2.bar(x - 1.5 * bar_width, imb100_baseline, bar_width,
                        label="Baseline", color=COLOR_BASELINE, edgecolor="white")
bars_decov    = ax2.bar(x - 0.5 * bar_width, imb100_decov,    bar_width,
                        label="DeCov",    color=COLOR_DECOV,    edgecolor="white")
bars_vcreg    = ax2.bar(x + 0.5 * bar_width, imb100_vcreg,    bar_width,
                        label="VCReg",    color=COLOR_VCREG,    edgecolor="white")
bars_dcsr     = ax2.bar(x + 1.5 * bar_width, imb100_dcsr_v2,  bar_width,
                        label="DCSR v2",  color=COLOR_DCSR,     edgecolor="white")

# Add value labels on top of each bar
for bars in [bars_baseline, bars_decov, bars_vcreg, bars_dcsr]:
    for bar in bars:
        height = bar.get_height()
        ax2.annotate(f"{height:.1f}",
                     xy=(bar.get_x() + bar.get_width() / 2, height),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", va="bottom", fontsize=8)

ax2.set_xticks(x)
ax2.set_xticklabels(shot_groups, fontsize=11)
ax2.set_ylabel("Test Accuracy (%)", fontsize=12)
ax2.set_title("EXP-2: Per-Group Accuracy at Imbalance Factor 100",
              fontsize=13, fontweight="bold")

ax2.legend(loc="upper right", fontsize=10, framealpha=0.9)
ax2.grid(True, alpha=0.4, axis="y")

fig2.tight_layout()

fig2.savefig(f"{out_dir}/exp2_longtail_shot_breakdown.png", bbox_inches="tight")
fig2.savefig(f"{out_dir}/exp2_longtail_shot_breakdown.pdf", bbox_inches="tight")
print(f"Saved PNG: {out_dir}/exp2_longtail_shot_breakdown.png")
print(f"Saved PDF: {out_dir}/exp2_longtail_shot_breakdown.pdf")
plt.close(fig2)
