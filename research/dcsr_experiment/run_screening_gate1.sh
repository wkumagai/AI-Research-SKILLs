#!/usr/bin/env bash
# run_screening_gate1.sh — Gate-1 (2 epochs) screening for candidates A/B/C/D
set -euo pipefail

BASE="outputs/screen"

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

# ============================================================
# 0) Reference baselines at 2 epochs
# ============================================================
run_if_needed "base_E2" \
    --dataset cifar100 --epochs 2

run_if_needed "decov_E2" \
    --dataset cifar100 --epochs 2 \
    --use_decov --decov_gamma 0.05

run_if_needed "v2dual_E2" \
    --dataset cifar100 --epochs 2 \
    --use_dcsr_v2 --dcsr_v2_loss_type normalized_mse \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05

# ============================================================
# 1) Candidate A: Full-matrix Stein "fair conditions"
# ============================================================
for g in 1e-4 3e-4 1e-3; do
    run_if_needed "A_fullstein_E2_g${g}" \
        --dataset cifar100 --epochs 2 \
        --use_dcsr_v2 --dcsr_v2_loss_type stein \
        --dcsr_v2_gamma_shape $g \
        --dcsr_v2_stein_covbuf_batches 1 \
        --dcsr_v2_stein_gamma_warmup_steps 2000 \
        --dcsr_v2_stein_target_tail_k 128 \
        --dcsr_v2_stein_target_mix_rho 0.5 \
        --dcsr_v2_stein_jitter 1e-4
done

# ============================================================
# 2) Candidate B: Stein + decor
# ============================================================
for gs in 1e-4 3e-4 1e-3; do
    for gd in 0.02 0.05; do
        run_if_needed "B_stein_decor_E2_gs${gs}_gd${gd}" \
            --dataset cifar100 --epochs 2 \
            --use_dcsr_v2 --dcsr_v2_loss_type stein \
            --dcsr_v2_gamma_shape $gs --dcsr_v2_gamma_decor $gd \
            --dcsr_v2_stein_covbuf_batches 1 \
            --dcsr_v2_stein_gamma_warmup_steps 2000 \
            --dcsr_v2_stein_target_tail_k 128 \
            --dcsr_v2_stein_target_mix_rho 0.5 \
            --dcsr_v2_stein_jitter 1e-4
    done
done

# ============================================================
# 3) Candidate C: stein_diag + decor
# ============================================================
for gs in 0.05 0.1 0.2; do
    for gd in 0.05 0.1; do
        run_if_needed "C_stein_diag_E2_gs${gs}_gd${gd}" \
            --dataset cifar100 --epochs 2 \
            --use_dcsr_v2 --dcsr_v2_loss_type stein_diag \
            --dcsr_v2_gamma_shape $gs --dcsr_v2_gamma_decor $gd
    done
done

# ============================================================
# 4) Candidate D: stein_proj (unified)
# ============================================================
for K in 64 96; do
    for g in 1e-3 3e-3 1e-2; do
        run_if_needed "D_stein_proj_E2_K${K}_g${g}" \
            --dataset cifar100 --epochs 2 \
            --use_dcsr_v2 --dcsr_v2_loss_type stein_proj \
            --dcsr_v2_gamma_shape $g \
            --dcsr_v2_stein_proj_dim $K \
            --dcsr_v2_stein_jitter 1e-4
    done
done

# ============================================================
# Summary
# ============================================================
echo ""
echo "============================================================"
echo "GATE-1 SCREENING COMPLETE (2 epochs)"
echo "============================================================"
echo ""
printf "%-45s %s\n" "Experiment" "Best Val Acc"
printf "%-45s %s\n" "---------" "------------"
for d in $(ls -d ${BASE}/*_E2* 2>/dev/null | sort); do
    tag=$(basename "$d")
    if [[ -f "${d}/train.log" ]]; then
        acc=$(grep "Best Val Acc" "${d}/train.log" | tail -1 | sed 's/.*: *//')
        printf "%-45s %s\n" "${tag}" "${acc}"
    fi
done
