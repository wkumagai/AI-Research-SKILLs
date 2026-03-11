#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

BASE="outputs/lowdata_ext"
EPOCHS=10
SEED=42

run_if_needed() {
    local tag="$1"; shift
    local outdir="${BASE}/${tag}"
    if [[ -f "${outdir}/final_model.pt" ]]; then
        echo "SKIP (done): ${tag}"
        return 0
    fi
    echo "RUN: ${tag}"
    mkdir -p "${outdir}"
    python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/train.log"
    echo "DONE: ${tag}"
}

for model in vit_tiny_patch16_224 resnet18; do
    if [[ "${model}" == "vit_tiny_patch16_224" ]]; then arch="vit"; else arch="resnet18"; fi

    run_if_needed "cifar100_10pct_${arch}_baseline" \
        --model_name "${model}" --dataset cifar100 --data_fraction 0.10 --epochs ${EPOCHS} --seed ${SEED}

    run_if_needed "cifar100_10pct_${arch}_decov" \
        --model_name "${model}" --dataset cifar100 --data_fraction 0.10 --epochs ${EPOCHS} --seed ${SEED} \
        --use_decov --decov_gamma 0.05

    run_if_needed "cifar100_10pct_${arch}_vcreg" \
        --model_name "${model}" --dataset cifar100 --data_fraction 0.10 --epochs ${EPOCHS} --seed ${SEED} \
        --use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05

    run_if_needed "cifar100_10pct_${arch}_dcsr_v2" \
        --model_name "${model}" --dataset cifar100 --data_fraction 0.10 --epochs ${EPOCHS} --seed ${SEED} \
        --use_dcsr_v2 --dcsr_v2_loss_type normalized_mse --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1
done

echo "CIFAR-100 10% COMPLETE"
for d in ${BASE}/cifar100_10pct_*/; do
    tag=$(basename "$d")
    acc=$(grep "Best Val Acc" "${d}train.log" 2>/dev/null | tail -1 | sed 's/.*: *//')
    printf "%-45s %s\n" "$tag" "$acc"
done
