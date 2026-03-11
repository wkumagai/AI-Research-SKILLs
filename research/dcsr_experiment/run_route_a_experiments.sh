#!/usr/bin/env bash
# run_route_a_experiments.sh — Route A (Stein divergence unified loss) comparison
# 5 experiments: baseline, decov, v2_dual, v3_stein, v3_stein_lowdata10
set -euo pipefail

BASE="outputs/quick_unified"

run_if_needed() {
    local tag="$1"; shift
    local outdir="${BASE}/${tag}"
    if [[ -f "${outdir}/final_model.pt" ]]; then
        echo "SKIP (done): ${tag}"
        return 0
    fi
    echo "=========================================="
    echo "RUN: ${tag}"
    echo "=========================================="
    mkdir -p "${outdir}"
    python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/train.log"
    echo "DONE: ${tag}"
    echo ""
}

# 1) Baseline
run_if_needed "baseline" \
    --dataset cifar100 --epochs 30

# 2) DeCov
run_if_needed "decov" \
    --dataset cifar100 --epochs 30 \
    --use_decov --decov_gamma 0.05

# 3) DCSR v2 dual (normalized_mse)
run_if_needed "v2_dual" \
    --dataset cifar100 --epochs 30 \
    --use_dcsr_v2 --dcsr_v2_loss_type normalized_mse \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05

# 4) Route A: Stein unified loss
run_if_needed "v3_stein" \
    --dataset cifar100 --epochs 30 \
    --use_dcsr_v2 --dcsr_v2_loss_type stein \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.0

# 5) Route A: Stein unified loss (low-data 10%)
run_if_needed "v3_stein_lowdata10" \
    --dataset cifar100 --epochs 30 --data_fraction 0.1 \
    --use_dcsr_v2 --dcsr_v2_loss_type stein \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.0

echo ""
echo "============================================================"
echo "ALL ROUTE A EXPERIMENTS COMPLETE"
echo "============================================================"
echo ""
echo "Results:"
for d in baseline decov v2_dual v3_stein v3_stein_lowdata10; do
    if [[ -f "${BASE}/${d}/train.log" ]]; then
        acc=$(grep "Best Val Acc" "${BASE}/${d}/train.log" | tail -1 | sed 's/.*: *//')
        echo "  ${d}: ${acc}"
    fi
done
