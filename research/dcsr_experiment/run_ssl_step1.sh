#!/usr/bin/env bash
# run_ssl_step1.sh — SSL Step 1: VICReg & Barlow Twins ± DCSR on CIFAR-100
#
# Memo3 Step 1 (adapted for MPS): Preliminary SSL experiments
# - 10 epochs (scaled from 200 for MPS feasibility)
# - ResNet-18 backbone, 2048-dim projector (3-4x faster than ResNet-50)
# - Batch size 128
# - Evaluation: linear probe after pretraining
#
# Conditions (6 runs):
#   1. VICReg baseline
#   2. VICReg + DCSR (gamma_shape=0.1, gamma_decor=0.05, top_k=128)
#   3. VICReg + DCSR (gamma_shape=0.2, gamma_decor=0.1, top_k=128) — stronger
#   4. Barlow Twins baseline
#   5. Barlow Twins + DCSR (gamma_shape=0.1, gamma_decor=0.05, top_k=128)
#   6. Barlow Twins + DCSR (gamma_shape=0.2, gamma_decor=0.1, top_k=128) — stronger
#
# Completed runs (identified by backbone.pt) are skipped automatically.
#
# Usage:
#   bash run_ssl_step1.sh

set -euo pipefail
cd "$(dirname "$0")"

# ============================================================
# Configuration
# ============================================================

EPOCHS=10
BATCH_SIZE=128
SEED=42
LR=3e-4
WD=1e-4
BACKBONE=resnet18
DATASET=cifar100
BASE="outputs/ssl_step1"

# ============================================================
# Helper: skip-if-done runner
# ============================================================

TOTAL=0
SKIPPED=0
FAILED=0

run_if_needed() {
    local tag="$1"; shift
    local outdir="${BASE}/${tag}"
    TOTAL=$((TOTAL + 1))

    if [[ -f "${outdir}/backbone.pt" ]]; then
        echo "SKIP (done): ${tag}"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi

    echo "=========================================="
    echo "RUN: ${tag}  [${TOTAL}/6]"
    echo "=========================================="
    mkdir -p "${outdir}"
    if python3 train_ssl.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/train.log"; then
        echo "DONE: ${tag}"
    else
        echo "FAILED: ${tag}"
        FAILED=$((FAILED + 1))
    fi
    echo ""
}

# ============================================================
# Common args
# ============================================================

PROJECTOR_DIM=2048
COMMON="--backbone ${BACKBONE} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --lr ${LR} --wd ${WD} --seed ${SEED} --projector_dim ${PROJECTOR_DIM}"

# ============================================================
# 1. VICReg baseline
# ============================================================
run_if_needed "vicreg_baseline" \
    --method vicreg ${COMMON}

# ============================================================
# 2. VICReg + DCSR (moderate: s=0.1, d=0.05)
# ============================================================
run_if_needed "vicreg_dcsr_s01_d005" \
    --method vicreg ${COMMON} \
    --use_dcsr \
    --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.1 \
    --dcsr_gamma_decor 0.05 \
    --dcsr_top_k 128

# ============================================================
# 3. VICReg + DCSR (strong: s=0.2, d=0.1)
# ============================================================
run_if_needed "vicreg_dcsr_s02_d01" \
    --method vicreg ${COMMON} \
    --use_dcsr \
    --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.2 \
    --dcsr_gamma_decor 0.1 \
    --dcsr_top_k 128

# ============================================================
# 4. Barlow Twins baseline
# ============================================================
run_if_needed "barlow_baseline" \
    --method barlow_twins ${COMMON}

# ============================================================
# 5. Barlow Twins + DCSR (moderate: s=0.1, d=0.05)
# ============================================================
run_if_needed "barlow_dcsr_s01_d005" \
    --method barlow_twins ${COMMON} \
    --use_dcsr \
    --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.1 \
    --dcsr_gamma_decor 0.05 \
    --dcsr_top_k 128

# ============================================================
# 6. Barlow Twins + DCSR (strong: s=0.2, d=0.1)
# ============================================================
run_if_needed "barlow_dcsr_s02_d01" \
    --method barlow_twins ${COMMON} \
    --use_dcsr \
    --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.2 \
    --dcsr_gamma_decor 0.1 \
    --dcsr_top_k 128

# ============================================================
# Summary
# ============================================================

echo ""
echo "============================================================"
echo "SSL STEP 1 EXPERIMENTS COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
echo ""

# Print results
echo "------------------------------------------------------------"
echo " Results: Linear Probe Accuracy"
echo "------------------------------------------------------------"
printf "%-35s  %s\n" "Experiment" "Linear Probe Acc"
printf "%-35s  %s\n" "---------" "----------------"

for d in $(ls -d "${BASE}"/* 2>/dev/null | sort); do
    tag=$(basename "$d")
    if [[ -f "${d}/train.log" ]]; then
        probe_acc=$(grep -i "Linear probe" "${d}/train.log" 2>/dev/null | tail -1 | grep -oE '[0-9]+\.[0-9]+%' || echo "N/A")
        printf "%-35s  %s\n" "${tag}" "${probe_acc}"
    else
        printf "%-35s  %s\n" "${tag}" "(no log)"
    fi
done

echo ""
echo "Results directory: ${BASE}/"
