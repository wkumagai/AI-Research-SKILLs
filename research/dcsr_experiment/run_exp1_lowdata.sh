#!/usr/bin/env bash
# run_exp1_lowdata.sh — EXP-1: Low-data label efficiency
#
# CIFAR-100, ViT-tiny (Phase 1), 3 seeds × 6 fractions × 4 methods = 72 runs
# 30 epochs each, val_split=0.1, output: results/exp1_lowdata/
#
# Completed runs (metrics.json exists) are skipped.

set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=30
BATCH_SIZE=128
MODEL=vit_tiny_patch16_224
DATASET=cifar100
BASE="results/exp1_lowdata"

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

# Common args
common="--model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --val_split 0.1"

# ============================================================
# Phase 1: ViT-tiny, all fractions, all methods, 3 seeds
# ============================================================

for seed in 0 1 2; do
    for frac in 0.01 0.02 0.05 0.10 0.20 1.0; do
        # Label for directory name
        if [[ "$frac" == "1.0" ]]; then
            frac_label="100pct"
        else
            pct=$(echo "$frac * 100" | bc | sed 's/\.00$//' | sed 's/\.\(.*\)/\1/')
            frac_label="${pct}pct"
        fi

        for method in baseline decov vcreg dcsr_v2; do
            tag="vit_tiny/${frac_label}/${method}/seed_${seed}"
            outdir="${BASE}/${tag}"

            # Get method-specific args
            case "$method" in
                baseline) method_args="" ;;
                decov)    method_args="${decov_args}" ;;
                vcreg)    method_args="${vcreg_args}" ;;
                dcsr_v2)  method_args="${dcsr_v2_args}" ;;
            esac

            run_if_needed "${tag}" "${outdir}" \
                ${common} --seed "${seed}" --data_fraction "${frac}" ${method_args}
        done
    done
done

# ============================================================
# Summary
# ============================================================

echo ""
echo "============================================================"
echo "EXP-1 LOW-DATA COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
echo ""

# Print results table
echo "Results by fraction (mean over seeds where available):"
echo ""
printf "%-10s  %-18s  %-18s  %-18s  %-18s\n" "Fraction" "Baseline" "DeCov" "VCReg" "DCSR v2"
printf "%-10s  %-18s  %-18s  %-18s  %-18s\n" "--------" "--------" "-----" "-----" "-------"

for frac_label in 1pct 2pct 5pct 10pct 20pct 100pct; do
    row="${frac_label}"
    for method in baseline decov vcreg dcsr_v2; do
        accs=""
        for seed in 0 1 2; do
            mfile="${BASE}/vit_tiny/${frac_label}/${method}/seed_${seed}/metrics.json"
            if [[ -f "$mfile" ]]; then
                acc=$(python3 -c "import json; print(f'{json.load(open(\"${mfile}\"))[\"best_val_acc\"]*100:.2f}')" 2>/dev/null || echo "")
                if [[ -n "$acc" ]]; then
                    accs="${accs}${acc} "
                fi
            fi
        done
        if [[ -n "$accs" ]]; then
            mean_std=$(python3 -c "
import numpy as np
vals = [float(x) for x in '${accs}'.split()]
print(f'{np.mean(vals):.2f}±{np.std(vals):.2f}')
" 2>/dev/null || echo "N/A")
            row="${row}  ${mean_std}"
        else
            row="${row}  ---"
        fi
    done
    printf "%-10s  %-18s  %-18s  %-18s  %-18s\n" ${row}
done

echo ""
echo "Results directory: ${BASE}/"
