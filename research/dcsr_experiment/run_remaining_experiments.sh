#!/usr/bin/env bash
# run_remaining_experiments.sh — Run ALL 24 multi-arch/multi-dataset experiments (resumable)
#
# This script defines all 24 experiments across 2 phases.
# Before running each experiment, it checks if final_model.pt already exists
# in the output directory. If so, it skips the experiment, making this script
# fully resumable: just re-run after a reboot and it picks up where it left off.
#
# Phase 1 — Cross-Architecture on CIFAR-100 (12 runs):
#   vit_tiny_patch16_224 x cifar100 x (baseline, decov, dcsr_v2) x (1.0, 0.1)
#   resnet18             x cifar100 x (baseline, decov, dcsr_v2) x (1.0, 0.1)
#
# Phase 2 — Cross-Dataset (12 runs):
#   vit_tiny_patch16_224 x (cifar10, stl10) x (baseline, decov, dcsr_v2) x 1.0
#   resnet18             x (cifar10, stl10) x (baseline, decov, dcsr_v2) x 1.0

set -euo pipefail

EPOCHS=10
SEED=42
BASE_OUTPUT="outputs/multi_arch"
DCSR_V2_ARGS="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type normalized_mse"
DECOV_ARGS="--use_decov --decov_gamma 0.05"

COMPLETED=0
SKIPPED=0
FAILED=0
TOTAL=0

run_experiment() {
    local model="$1"
    local dataset="$2"
    local method="$3"
    local fraction="$4"
    local tag="${model}_${dataset}_${method}_frac${fraction}"
    local outdir="${BASE_OUTPUT}/${tag}"

    TOTAL=$((TOTAL + 1))

    # --- Resumability check: skip if final_model.pt already exists ---
    if [ -f "${outdir}/final_model.pt" ]; then
        echo "SKIP: ${tag} (already completed)"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi

    echo "=========================================="
    echo "RUN: ${tag}"
    echo "  Model:    ${model}"
    echo "  Dataset:  ${dataset}"
    echo "  Method:   ${method}"
    echo "  Fraction: ${fraction}"
    echo "  Output:   ${outdir}"
    echo "=========================================="

    local method_args=""
    case "${method}" in
        baseline) method_args="" ;;
        decov)    method_args="${DECOV_ARGS}" ;;
        dcsr_v2)  method_args="${DCSR_V2_ARGS}" ;;
        *)        echo "ERROR: Unknown method: ${method}"; FAILED=$((FAILED + 1)); return 1 ;;
    esac

    mkdir -p "${outdir}"
    if python3 train.py \
        --model_name "${model}" \
        --dataset "${dataset}" \
        --epochs "${EPOCHS}" \
        --seed "${SEED}" \
        --data_fraction "${fraction}" \
        --output_dir "${outdir}" \
        ${method_args} 2>&1 | tee "${outdir}/train.log"; then
        # Check PIPESTATUS for the python3 command (element 0 of the pipe)
        :
    fi

    if [ -f "${outdir}/final_model.pt" ]; then
        COMPLETED=$((COMPLETED + 1))
        echo "DONE: ${tag}"
    else
        FAILED=$((FAILED + 1))
        echo "FAIL: ${tag} (final_model.pt not found)"
    fi
    echo ""
}

echo "############################################################"
echo "# ALL 24 EXPERIMENTS (resumable)"
echo "# Started: $(date)"
echo "############################################################"
echo ""

# =================================================================
# Phase 1: Cross-Architecture on CIFAR-100 (12 runs)
# =================================================================
echo "============================================================"
echo "# Phase 1: Cross-Architecture on CIFAR-100"
echo "============================================================"
echo ""

# --- ViT-tiny on CIFAR-100 ---
echo "--- ViT-tiny on CIFAR-100 (6 runs) ---"
run_experiment vit_tiny_patch16_224 cifar100 baseline 1.0
run_experiment vit_tiny_patch16_224 cifar100 decov    1.0
run_experiment vit_tiny_patch16_224 cifar100 dcsr_v2  1.0
run_experiment vit_tiny_patch16_224 cifar100 baseline 0.1
run_experiment vit_tiny_patch16_224 cifar100 decov    0.1
run_experiment vit_tiny_patch16_224 cifar100 dcsr_v2  0.1

# --- ResNet-18 on CIFAR-100 ---
echo "--- ResNet-18 on CIFAR-100 (6 runs) ---"
run_experiment resnet18 cifar100 baseline 1.0
run_experiment resnet18 cifar100 decov    1.0
run_experiment resnet18 cifar100 dcsr_v2  1.0
run_experiment resnet18 cifar100 baseline 0.1
run_experiment resnet18 cifar100 decov    0.1
run_experiment resnet18 cifar100 dcsr_v2  0.1

# =================================================================
# Phase 2: Cross-Dataset — CIFAR-10 and STL-10 (12 runs)
# =================================================================
echo "============================================================"
echo "# Phase 2: Cross-Dataset (CIFAR-10, STL-10)"
echo "============================================================"
echo ""

# --- ViT-tiny on CIFAR-10 ---
echo "--- ViT-tiny on CIFAR-10 (3 runs) ---"
run_experiment vit_tiny_patch16_224 cifar10 baseline 1.0
run_experiment vit_tiny_patch16_224 cifar10 decov    1.0
run_experiment vit_tiny_patch16_224 cifar10 dcsr_v2  1.0

# --- ViT-tiny on STL-10 ---
echo "--- ViT-tiny on STL-10 (3 runs) ---"
run_experiment vit_tiny_patch16_224 stl10 baseline 1.0
run_experiment vit_tiny_patch16_224 stl10 decov    1.0
run_experiment vit_tiny_patch16_224 stl10 dcsr_v2  1.0

# --- ResNet-18 on CIFAR-10 ---
echo "--- ResNet-18 on CIFAR-10 (3 runs) ---"
run_experiment resnet18 cifar10 baseline 1.0
run_experiment resnet18 cifar10 decov    1.0
run_experiment resnet18 cifar10 dcsr_v2  1.0

# --- ResNet-18 on STL-10 ---
echo "--- ResNet-18 on STL-10 (3 runs) ---"
run_experiment resnet18 stl10 baseline 1.0
run_experiment resnet18 stl10 decov    1.0
run_experiment resnet18 stl10 dcsr_v2  1.0

# =================================================================
# Summary
# =================================================================
echo ""
echo "############################################################"
echo "# EXPERIMENT SUMMARY"
echo "############################################################"
echo "  Total:     ${TOTAL}"
echo "  Completed: ${COMPLETED} (ran successfully this session)"
echo "  Skipped:   ${SKIPPED} (already completed previously)"
echo "  Failed:    ${FAILED}"
echo "  Finished:  $(date)"
echo "  Results:   ${BASE_OUTPUT}/"
echo "############################################################"

if [ "${FAILED}" -gt 0 ]; then
    echo ""
    echo "WARNING: ${FAILED} experiment(s) failed. Check train.log in each output dir."
    exit 1
fi
