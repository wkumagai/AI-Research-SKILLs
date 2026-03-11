#!/usr/bin/env bash
# run_multi_arch_experiments.sh — Multi-architecture & multi-dataset DCSR v2 validation
#
# Usage:
#   bash run_multi_arch_experiments.sh [--phase1] [--phase2] [--all]
#   Default: --all (runs both phases)
#
# Outputs are saved to: outputs/multi_arch/<model>_<dataset>_<method>_<fraction>/

set -euo pipefail

EPOCHS=10
SEED=42
BASE_OUTPUT="outputs/multi_arch"
DCSR_V2_ARGS="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type normalized_mse"
DECOV_ARGS="--use_decov --decov_gamma 0.05"

run_experiment() {
    local model="$1"
    local dataset="$2"
    local method="$3"
    local fraction="$4"
    local tag="${model}_${dataset}_${method}_frac${fraction}"
    local outdir="${BASE_OUTPUT}/${tag}"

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
        *)        echo "Unknown method: ${method}"; exit 1 ;;
    esac

    mkdir -p "${outdir}"
    python3 train.py \
        --model_name "${model}" \
        --dataset "${dataset}" \
        --epochs "${EPOCHS}" \
        --seed "${SEED}" \
        --data_fraction "${fraction}" \
        --output_dir "${outdir}" \
        ${method_args} 2>&1 | tee "${outdir}/train.log"

    echo "DONE: ${tag}"
    echo ""
}

# ========== Phase 1: Cross-Architecture on CIFAR-100 ==========
run_phase1() {
    echo "############################################################"
    echo "# PHASE 1: Cross-Architecture on CIFAR-100"
    echo "############################################################"

    for model in vit_tiny_patch16_224 resnet18; do
        for fraction in 1.0 0.1; do
            for method in baseline decov dcsr_v2; do
                run_experiment "${model}" cifar100 "${method}" "${fraction}"
            done
        done
    done
}

# ========== Phase 2: Cross-Dataset on ViT-tiny + ResNet-18 ==========
run_phase2() {
    echo "############################################################"
    echo "# PHASE 2: Cross-Dataset (CIFAR-10, STL-10)"
    echo "############################################################"

    for model in vit_tiny_patch16_224 resnet18; do
        for dataset in cifar10 stl10; do
            for method in baseline decov dcsr_v2; do
                run_experiment "${model}" "${dataset}" "${method}" 1.0
            done
        done
    done
}

# ========== Main ==========
PHASE="${1:---all}"

case "${PHASE}" in
    --phase1) run_phase1 ;;
    --phase2) run_phase2 ;;
    --all)    run_phase1; run_phase2 ;;
    *)        echo "Usage: $0 [--phase1|--phase2|--all]"; exit 1 ;;
esac

echo ""
echo "============================================================"
echo "ALL EXPERIMENTS COMPLETE"
echo "Results in: ${BASE_OUTPUT}/"
echo "============================================================"
