#!/usr/bin/env bash
# run_exp3_corruption.sh — EXP-3: Common corruption robustness
#
# CIFAR-100 clean train -> CIFAR-100-C eval
# ViT-tiny, 3 seeds x 4 methods = 12 training runs + 12 corruption evals
# 30 epochs, output: results/exp3_corruption/
#
# Completed runs (metrics.json exists) are skipped.
# EXP-1 100% checkpoints are reused when available.

set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=30
BATCH_SIZE=128
MODEL=vit_tiny_patch16_224
DATASET=cifar100
BASE="results/exp3_corruption"

TOTAL=0
SKIPPED=0
FAILED=0

# Method templates
baseline_args=""
decov_args="--use_decov --decov_gamma 0.05"
vcreg_args="--use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05"
dcsr_v2_args="--use_dcsr_v2 --dcsr_v2_loss_type normalized_mse --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1"
common="--model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --val_split 0.1"

echo "============================================================"
echo "EXP-3: COMMON CORRUPTION ROBUSTNESS"
echo "============================================================"
echo "Model:   ${MODEL}"
echo "Dataset: ${DATASET} (clean train -> CIFAR-100-C eval)"
echo "Epochs:  ${EPOCHS}"
echo "Methods: baseline, decov, vcreg, dcsr_v2"
echo "Seeds:   0, 1, 2"
echo "Output:  ${BASE}/"
echo "============================================================"
echo ""

# ====================================================================
# Phase 1: Training (reuse EXP-1 100% if available)
# ====================================================================
echo "============ PHASE 1: TRAINING ============"
for seed in 0 1 2; do
    for method in baseline decov vcreg dcsr_v2; do
        tag="vit_tiny/${method}/seed_${seed}"
        outdir="${BASE}/${tag}"
        exp1_ckpt="results/exp1_lowdata/vit_tiny/100pct/${method}/seed_${seed}/best_model.pt"

        TOTAL=$((TOTAL + 1))

        if [[ -f "${outdir}/metrics.json" ]]; then
            echo "SKIP train: ${tag}"
            SKIPPED=$((SKIPPED + 1))
        elif [[ -f "${exp1_ckpt}" ]]; then
            echo "REUSE EXP-1 checkpoint: ${tag}"
            mkdir -p "${outdir}"
            cp "${exp1_ckpt}" "${outdir}/best_model.pt"
            # Also copy metrics and config if available.
            exp1_dir="results/exp1_lowdata/vit_tiny/100pct/${method}/seed_${seed}"
            [[ -f "${exp1_dir}/metrics.json" ]] && cp "${exp1_dir}/metrics.json" "${outdir}/"
            [[ -f "${exp1_dir}/config.yaml" ]] && cp "${exp1_dir}/config.yaml" "${outdir}/"
        else
            echo "TRAIN: ${tag}"
            case "$method" in
                baseline) method_args="" ;;
                decov)    method_args="${decov_args}" ;;
                vcreg)    method_args="${vcreg_args}" ;;
                dcsr_v2)  method_args="${dcsr_v2_args}" ;;
            esac
            mkdir -p "${outdir}"
            python3 train.py ${common} --seed "${seed}" ${method_args} --output_dir "${outdir}" 2>&1 | tee "${outdir}/stdout.log" || {
                echo "FAILED train: ${tag}"
                FAILED=$((FAILED + 1))
            }
        fi
    done
done

# ====================================================================
# Phase 2: Corruption evaluation
# ====================================================================
echo ""
echo "============ PHASE 2: CORRUPTION EVALUATION ============"
for seed in 0 1 2; do
    for method in baseline decov vcreg dcsr_v2; do
        tag="vit_tiny/${method}/seed_${seed}"
        outdir="${BASE}/${tag}"
        ckpt="${outdir}/best_model.pt"

        if [[ -f "${outdir}/corruption_results.json" ]]; then
            echo "SKIP eval: ${tag}"
            continue
        fi

        if [[ ! -f "${ckpt}" ]]; then
            echo "NO CHECKPOINT: ${tag} — skipping eval"
            continue
        fi

        echo "EVAL: ${tag}"
        python3 eval_corruption.py \
            --model_name ${MODEL} \
            --checkpoint_path "${ckpt}" \
            --dataset ${DATASET} \
            --batch_size 256 \
            --output_dir "${outdir}" 2>&1 | tee "${outdir}/corruption_eval.log" || {
                echo "FAILED eval: ${tag}"
                FAILED=$((FAILED + 1))
            }
    done
done

echo ""
echo "============================================================"
echo "EXP-3 CORRUPTION COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
