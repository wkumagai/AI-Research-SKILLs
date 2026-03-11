#!/usr/bin/env bash
# run_ssl_ablation.sh — VICReg + DCSR systematic ablation
#
# Goal: Identify why DCSR hurts VICReg baseline and find settings that help.
#
# Priority 1: DCSR shape-only (covariance conflict hypothesis)
# Priority 2: Weaker DCSR (shape+decor)
# Priority 3: Apply on pre-projector feature
# Priority 4: Replace VICReg covariance with DCSR
#
# All runs: 5 epochs, ResNet-18, CIFAR-100, batch_size=128, projector_dim=2048
# Completed runs (backbone.pt exists) are skipped.

set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=5
BATCH_SIZE=128
SEED=42
LR=3e-4
WD=1e-4
BACKBONE=resnet18
DATASET=cifar100
PROJ_DIM=2048
BASE="outputs/ssl_ablation"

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
    echo "RUN: ${tag}  [${TOTAL}]"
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

COMMON="--method vicreg --backbone ${BACKBONE} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --lr ${LR} --wd ${WD} --seed ${SEED} --projector_dim ${PROJ_DIM}"

# ============================================================
# Baseline
# ============================================================
run_if_needed "P0_baseline" \
    ${COMMON}

# ============================================================
# Priority 1: Shape-only (gamma_decor=0)
# ============================================================
run_if_needed "P1_shape_only_g002" \
    ${COMMON} \
    --use_dcsr --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.02 --dcsr_gamma_decor 0.0 --dcsr_top_k 128

run_if_needed "P1_shape_only_g005" \
    ${COMMON} \
    --use_dcsr --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.05 --dcsr_gamma_decor 0.0 --dcsr_top_k 128

# ============================================================
# Priority 2: Weak shape+decor
# ============================================================
run_if_needed "P2_weak_s002_d001" \
    ${COMMON} \
    --use_dcsr --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.02 --dcsr_gamma_decor 0.01 --dcsr_top_k 128

# ============================================================
# Priority 3: Apply on backbone (pre-projector)
# ============================================================
run_if_needed "P3_backbone_shape_g002" \
    ${COMMON} \
    --use_dcsr --dcsr_apply_on backbone \
    --dcsr_gamma_shape 0.02 --dcsr_gamma_decor 0.0 --dcsr_top_k 128

run_if_needed "P3_backbone_shape_g005" \
    ${COMMON} \
    --use_dcsr --dcsr_apply_on backbone \
    --dcsr_gamma_shape 0.05 --dcsr_gamma_decor 0.0 --dcsr_top_k 128

run_if_needed "P3_backbone_s002_d001" \
    ${COMMON} \
    --use_dcsr --dcsr_apply_on backbone \
    --dcsr_gamma_shape 0.02 --dcsr_gamma_decor 0.01 --dcsr_top_k 128

# ============================================================
# Priority 4: Replace VICReg covariance with DCSR
# ============================================================

# 4a: Disable VICReg cov entirely, use DCSR shape+decor
run_if_needed "P4a_replace_cov_off_s005_d002" \
    ${COMMON} \
    --lambda_cov_scale 0.0 \
    --use_dcsr --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.05 --dcsr_gamma_decor 0.02 --dcsr_top_k 128

# 4b: Reduce VICReg cov to 1/4, add weak DCSR
run_if_needed "P4b_cov025_s002_d001" \
    ${COMMON} \
    --lambda_cov_scale 0.25 \
    --use_dcsr --dcsr_apply_on projector \
    --dcsr_gamma_shape 0.02 --dcsr_gamma_decor 0.01 --dcsr_top_k 128

# ============================================================
# Summary
# ============================================================

echo ""
echo "============================================================"
echo "SSL ABLATION COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
echo ""

# Print results table
printf "%-40s  %-14s  %-10s  %-10s\n" "Condition" "Probe Acc" "Var Loss" "Cov Loss"
printf "%-40s  %-14s  %-10s  %-10s\n" "--------" "---------" "--------" "--------"

for d in $(ls -d "${BASE}"/P* 2>/dev/null | sort); do
    tag=$(basename "$d")
    if [[ -f "${d}/train.log" ]]; then
        probe=$(grep -i "Best linear probe" "${d}/train.log" 2>/dev/null | tail -1 | grep -oE '[0-9]+\.[0-9]+%' || echo "N/A")
        var=$(grep "Epoch   5/" "${d}/train.log" 2>/dev/null | grep -oE 'Var: [0-9.]+' | head -1 | sed 's/Var: //' || echo "N/A")
        cov=$(grep "Epoch   5/" "${d}/train.log" 2>/dev/null | grep -oE 'Cov: [0-9.]+' | head -1 | sed 's/Cov: //' || echo "N/A")
        printf "%-40s  %-14s  %-10s  %-10s\n" "${tag}" "${probe}" "${var}" "${cov}"
    else
        printf "%-40s  %-14s  %-10s  %-10s\n" "${tag}" "(no log)" "" ""
    fi
done

echo ""
echo "Results directory: ${BASE}/"
