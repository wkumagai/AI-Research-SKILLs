#!/usr/bin/env bash
# run_exp2_longtail.sh — EXP-2: Long-tail class imbalance
#
# CIFAR-100-LT, ViT-tiny, 3 seeds x 3 imbalance factors x 4 methods = 36 runs
# 30 epochs each, val_split=0.1, output: results/exp2_longtail/
#
# Completed runs (metrics.json exists) are skipped.

set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=30
BATCH_SIZE=128
MODEL=vit_tiny_patch16_224
DATASET=cifar100
BASE="results/exp2_longtail"

TOTAL=0
SKIPPED=0
FAILED=0

run_if_needed() {
    local tag="$1"; shift
    local outdir="$1"; shift
    TOTAL=$((TOTAL + 1))

    if [[ -f "${outdir}/metrics.json" ]]; then
        echo "SKIP: ${tag}"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi

    echo "=========================================="
    echo "RUN [${TOTAL}]: ${tag}"
    echo "=========================================="
    mkdir -p "${outdir}"
    if python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/stdout.log"; then
        echo "DONE: ${tag}"
    else
        echo "FAILED: ${tag}"
        FAILED=$((FAILED + 1))
    fi
}

# Method argument templates
baseline_args=""
decov_args="--use_decov --decov_gamma 0.05"
vcreg_args="--use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05"
dcsr_v2_args="--use_dcsr_v2 --dcsr_v2_loss_type normalized_mse --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1"

common="--model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --val_split 0.1"

for seed in 0 1 2; do
    for imb in 10 50 100; do
        for method in baseline decov vcreg dcsr_v2; do
            tag="vit_tiny/imb_${imb}/${method}/seed_${seed}"
            outdir="${BASE}/${tag}"

            case "$method" in
                baseline) method_args="" ;;
                decov)    method_args="${decov_args}" ;;
                vcreg)    method_args="${vcreg_args}" ;;
                dcsr_v2)  method_args="${dcsr_v2_args}" ;;
            esac

            run_if_needed "${tag}" "${outdir}" \
                ${common} --seed "${seed}" --imbalance_factor "${imb}" ${method_args}
        done
    done
done

# ============================================================
# Summary
# ============================================================

echo ""
echo "============================================================"
echo "EXP-2 LONG-TAIL COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
echo ""

# Print results table
echo "Results by imbalance factor (mean over seeds where available):"
echo ""
printf "%-12s  %-8s  %-18s  %-18s  %-18s  %-18s\n" "Imb.Factor" "Metric" "Baseline" "DeCov" "VCReg" "DCSR v2"
printf "%-12s  %-8s  %-18s  %-18s  %-18s  %-18s\n" "----------" "------" "--------" "-----" "-----" "-------"

for imb in 10 50 100; do
    for metric_key in balanced_acc many_shot_acc medium_shot_acc few_shot_acc; do
        row="imb_${imb}  ${metric_key}"
        for method in baseline decov vcreg dcsr_v2; do
            vals=""
            for seed in 0 1 2; do
                mfile="${BASE}/vit_tiny/imb_${imb}/${method}/seed_${seed}/metrics.json"
                if [[ -f "$mfile" ]]; then
                    val=$(python3 -c "import json; m=json.load(open('${mfile}')); print(f'{m.get(\"${metric_key}\", 0)*100:.2f}')" 2>/dev/null || echo "")
                    if [[ -n "$val" ]]; then
                        vals="${vals}${val} "
                    fi
                fi
            done
            if [[ -n "$vals" ]]; then
                mean_std=$(python3 -c "
import numpy as np
vals = [float(x) for x in '${vals}'.split()]
print(f'{np.mean(vals):.2f}+/-{np.std(vals):.2f}')
" 2>/dev/null || echo "N/A")
                row="${row}  ${mean_std}"
            else
                row="${row}  ---"
            fi
        done
        echo "${row}"
    done
    echo ""
done

echo "Results directory: ${BASE}/"
