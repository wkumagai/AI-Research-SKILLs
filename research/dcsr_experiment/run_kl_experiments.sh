#!/usr/bin/env bash
set -euo pipefail

BASE="outputs/paper30"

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

# (1) Baseline 30ep
run_if_needed "baseline" \
    --dataset cifar100 --epochs 30 --seed 42

# (2) DeCov 30ep
run_if_needed "decov" \
    --dataset cifar100 --epochs 30 --seed 42 \
    --use_decov --decov_gamma 0.05

# (3) v2 dual (normalized_mse) 30ep
run_if_needed "v2_dual_mse" \
    --dataset cifar100 --epochs 30 --seed 42 \
    --use_dcsr_v2 --dcsr_v2_loss_type normalized_mse \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05

# (4) v2 dual + KL-eig 30ep
run_if_needed "v2_dual_kleig" \
    --dataset cifar100 --epochs 30 --seed 42 \
    --use_dcsr_v2 --dcsr_v2_loss_type kl_eig \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05

# (5) Gaussian-KL gamma sweep (10ep first)
for g in 1e-4 3e-4 1e-3; do
    run_if_needed "gausskl_E10_g${g}" \
        --dataset cifar100 --epochs 10 --seed 42 \
        --use_dcsr_v2 --dcsr_v2_loss_type gaussian_kl \
        --dcsr_v2_gamma_shape $g --no_dcsr_v2_use_dual
done

# Print 10ep results for Gaussian-KL to pick best gamma
echo ""
echo "=== Gaussian-KL 10ep gamma sweep ==="
for g in 1e-4 3e-4 1e-3; do
    tag="gausskl_E10_g${g}"
    if [[ -f "${BASE}/${tag}/train.log" ]]; then
        acc=$(grep "Best Val Acc" "${BASE}/${tag}/train.log" | tail -1 | sed 's/.*: *//')
        echo "  g=${g}: ${acc}"
    fi
done

# Find best gamma (we'll run all 3 at 30ep since it's just 3 runs)
for g in 1e-4 3e-4 1e-3; do
    run_if_needed "gausskl_E30_g${g}" \
        --dataset cifar100 --epochs 30 --seed 42 \
        --use_dcsr_v2 --dcsr_v2_loss_type gaussian_kl \
        --dcsr_v2_gamma_shape $g --no_dcsr_v2_use_dual
done

# Also run stein_diag best setting from Gate-1 at 30ep for comparison
run_if_needed "stein_diag_best" \
    --dataset cifar100 --epochs 30 --seed 42 \
    --use_dcsr_v2 --dcsr_v2_loss_type stein_diag \
    --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.05

# ============================================================
# Summary
# ============================================================
echo ""
echo "============================================================"
echo "TABLE 3 RESULTS (30 epochs, CIFAR-100, ViT-tiny)"
echo "============================================================"
echo ""
printf "%-35s %s\n" "Method" "Best Val Acc"
printf "%-35s %s\n" "------" "-----------"
for tag in baseline decov v2_dual_mse v2_dual_kleig stein_diag_best gausskl_E30_g1e-4 gausskl_E30_g3e-4 gausskl_E30_g1e-3; do
    if [[ -f "${BASE}/${tag}/train.log" ]]; then
        acc=$(grep "Best Val Acc" "${BASE}/${tag}/train.log" | tail -1 | sed 's/.*: *//')
        printf "%-35s %s\n" "${tag}" "${acc}"
    fi
done
