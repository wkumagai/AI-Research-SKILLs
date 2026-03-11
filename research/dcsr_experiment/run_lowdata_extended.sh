#!/usr/bin/env bash
# run_lowdata_extended.sh — Extended low-data regime experiments across datasets and architectures
#
# Runs 3 datasets x 2 architectures x 4 methods = 24 experiments total.
#
# Datasets and fractions:
#   - CIFAR-10  at 10% data (5000 -> 500 samples)
#   - STL-10    at 50% data (5000 -> 2500 samples)
#   - CIFAR-100 at  5% data (50000 -> 2500 samples)
#
# Architectures: ViT-tiny (vit_tiny_patch16_224), ResNet-18 (resnet18)
# Methods: Baseline, DeCov, VCReg, DCSR v2
#
# All runs: 10 epochs, seed=42
# Output: outputs/lowdata_ext/<dataset>_<pct>pct_<arch>_<method>/
#
# Completed runs (identified by final_model.pt) are skipped automatically.
#
# Usage:
#   bash run_lowdata_extended.sh

set -euo pipefail
cd "$(dirname "$0")"

# ============================================================
# Configuration
# ============================================================

EPOCHS=10
SEED=42
BASE="outputs/lowdata_ext"

# Method argument templates
BASELINE_ARGS=""
DECOV_ARGS="--use_decov --decov_gamma 0.05"
VCREG_ARGS="--use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05"
DCSR_V2_ARGS="--use_dcsr_v2 --dcsr_v2_loss_type normalized_mse --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1"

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

    if [[ -f "${outdir}/final_model.pt" ]]; then
        echo "SKIP (done): ${tag}"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi

    echo "=========================================="
    echo "RUN: ${tag}  [${TOTAL}/24]"
    echo "=========================================="
    mkdir -p "${outdir}"
    if python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/train.log"; then
        echo "DONE: ${tag}"
    else
        echo "FAILED: ${tag}"
        FAILED=$((FAILED + 1))
    fi
    echo ""
}

# ============================================================
# Generic runner for one dataset/fraction combination
# ============================================================

run_dataset_block() {
    local dataset="$1"
    local fraction="$2"
    local pct_label="$3"   # e.g. "10pct", "50pct", "5pct"

    echo "############################################################"
    echo "# ${dataset} @ ${pct_label} data (fraction=${fraction})"
    echo "############################################################"
    echo ""

    for model in vit_tiny_patch16_224 resnet18; do
        # Short architecture label for directory names
        local arch
        if [[ "${model}" == "vit_tiny_patch16_224" ]]; then
            arch="vit"
        else
            arch="resnet18"
        fi

        # Baseline
        run_if_needed "${dataset}_${pct_label}_${arch}_baseline" \
            --model_name "${model}" --dataset "${dataset}" \
            --data_fraction "${fraction}" --epochs "${EPOCHS}" --seed "${SEED}"

        # DeCov
        run_if_needed "${dataset}_${pct_label}_${arch}_decov" \
            --model_name "${model}" --dataset "${dataset}" \
            --data_fraction "${fraction}" --epochs "${EPOCHS}" --seed "${SEED}" \
            ${DECOV_ARGS}

        # VCReg
        run_if_needed "${dataset}_${pct_label}_${arch}_vcreg" \
            --model_name "${model}" --dataset "${dataset}" \
            --data_fraction "${fraction}" --epochs "${EPOCHS}" --seed "${SEED}" \
            ${VCREG_ARGS}

        # DCSR v2
        run_if_needed "${dataset}_${pct_label}_${arch}_dcsr_v2" \
            --model_name "${model}" --dataset "${dataset}" \
            --data_fraction "${fraction}" --epochs "${EPOCHS}" --seed "${SEED}" \
            ${DCSR_V2_ARGS}
    done

    echo ""
}

# ============================================================
# 1) CIFAR-10, 10% data (5000 -> 500 samples)
# ============================================================
run_dataset_block cifar10 0.10 "10pct"

# ============================================================
# 2) STL-10, 50% data (5000 -> 2500 samples)
# ============================================================
run_dataset_block stl10 0.50 "50pct"

# ============================================================
# 3) CIFAR-100, 5% data (50000 -> 2500 samples)
# ============================================================
run_dataset_block cifar100 0.05 "5pct"

# ============================================================
# 4) CIFAR-100, 10% data (50000 -> 5000 samples)
# ============================================================
run_dataset_block cifar100 0.10 "10pct"

# ============================================================
# Summary
# ============================================================

echo ""
echo "============================================================"
echo "LOW-DATA EXTENDED EXPERIMENTS COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
echo ""

# Print results table grouped by dataset
for dataset_block in "cifar10_10pct" "stl10_50pct" "cifar100_5pct" "cifar100_10pct"; do
    dataset_name="${dataset_block%%_*}"
    pct_label="${dataset_block#*_}"

    echo "------------------------------------------------------------"
    echo " ${dataset_name} @ ${pct_label}"
    echo "------------------------------------------------------------"
    printf "%-45s  %-12s  %s\n" "Experiment" "Best Val Acc" "Final Val Acc"
    printf "%-45s  %-12s  %s\n" "---------" "------------" "-------------"

    for d in $(ls -d "${BASE}/${dataset_block}"_* 2>/dev/null | sort); do
        tag=$(basename "$d")
        if [[ -f "${d}/train.log" ]]; then
            best_acc=$(grep -i "Best Val Acc" "${d}/train.log" 2>/dev/null | tail -1 | sed 's/.*: *//' || echo "N/A")
            final_acc=$(grep -i "Final Val Acc\|final.*val.*acc" "${d}/train.log" 2>/dev/null | tail -1 | sed 's/.*: *//' || echo "N/A")
            if [[ -z "${best_acc}" ]]; then best_acc="N/A"; fi
            if [[ -z "${final_acc}" ]]; then final_acc="N/A"; fi
            printf "%-45s  %-12s  %s\n" "${tag}" "${best_acc}" "${final_acc}"
        else
            printf "%-45s  %-12s  %s\n" "${tag}" "(no log)" ""
        fi
    done
    echo ""
done

echo "Results directory: ${BASE}/"
