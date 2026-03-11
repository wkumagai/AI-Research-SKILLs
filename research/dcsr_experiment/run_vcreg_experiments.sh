#!/usr/bin/env bash
# run_vcreg_experiments.sh — VCReg comparison experiments (resumable)
set -euo pipefail

EPOCHS=10
SEED=42
BASE_OUTPUT="outputs/multi_arch"
VCREG_ARGS="--use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05"

run_experiment() {
    local model="$1"
    local dataset="$2"
    local fraction="$3"
    local tag="${model}_${dataset}_vcreg_frac${fraction}"
    local outdir="${BASE_OUTPUT}/${tag}"

    # Skip if already completed
    if [[ -f "${outdir}/final_model.pt" ]]; then
        echo "SKIP (done): ${tag}"
        return 0
    fi

    echo "=========================================="
    echo "RUN: ${tag}"
    echo "  Model:    ${model}"
    echo "  Dataset:  ${dataset}"
    echo "  Fraction: ${fraction}"
    echo "=========================================="

    mkdir -p "${outdir}"
    python3 train.py \
        --model_name "${model}" \
        --dataset "${dataset}" \
        --epochs "${EPOCHS}" \
        --seed "${SEED}" \
        --data_fraction "${fraction}" \
        --output_dir "${outdir}" \
        ${VCREG_ARGS} 2>&1 | tee "${outdir}/train.log"

    echo "DONE: ${tag}"
    echo ""
}

# Phase 1: Cross-Architecture on CIFAR-100
for model in vit_tiny_patch16_224 resnet18; do
    for fraction in 1.0 0.1; do
        run_experiment "${model}" cifar100 "${fraction}"
    done
done

# Phase 2: Cross-Dataset
for model in vit_tiny_patch16_224 resnet18; do
    for dataset in cifar10 stl10; do
        run_experiment "${model}" "${dataset}" 1.0
    done
done

echo ""
echo "============================================================"
echo "ALL VCREG EXPERIMENTS COMPLETE"
echo "============================================================"
