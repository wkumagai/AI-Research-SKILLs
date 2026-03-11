#!/bin/bash
# DCSR v2 Experiments - Finding SOTA configurations
# Strategy: Test the most promising settings first (dual-objective, higher gamma, low-data)
set -e
cd "$(dirname "$0")"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTDIR="./outputs/v2_${TIMESTAMP}"
mkdir -p "$OUTDIR"

echo "======================================"
echo "DCSR v2 Experiments"
echo "Output: $OUTDIR"
echo "Start time: $(date)"
echo "======================================"

# =====================================================================
# Phase A: v2 Quick Ablation (10ep) - Find the best v2 configuration
# =====================================================================

echo ""
echo "===== Phase A: v2 Configuration Search (10ep each) ====="

# A1: v2 Dual-Objective (normalized_mse + decorrelation) - DEFAULT
echo "--- [A1] v2 Dual-Objective default (shape=0.1, decor=0.05, 10ep) ---"
python3 -u train.py --use_dcsr_v2 \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05 \
    --dcsr_v2_loss_type normalized_mse --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/a1_v2_default" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# A2: v2 Higher shape gamma (shape=0.2, decor=0.05)
echo "--- [A2] v2 Dual (shape=0.2, decor=0.05, 10ep) ---"
python3 -u train.py --use_dcsr_v2 \
    --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.05 \
    --dcsr_v2_loss_type normalized_mse --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/a2_v2_shape0.2" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# A3: v2 Higher decor gamma (shape=0.1, decor=0.1)
echo "--- [A3] v2 Dual (shape=0.1, decor=0.1, 10ep) ---"
python3 -u train.py --use_dcsr_v2 \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.1 \
    --dcsr_v2_loss_type normalized_mse --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/a3_v2_decor0.1" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# A4: v2 High both (shape=0.2, decor=0.1)
echo "--- [A4] v2 Dual (shape=0.2, decor=0.1, 10ep) ---"
python3 -u train.py --use_dcsr_v2 \
    --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --dcsr_v2_loss_type normalized_mse --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/a4_v2_high_both" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# A5: v2 Very high (shape=0.5, decor=0.1)
echo "--- [A5] v2 Dual (shape=0.5, decor=0.1, 10ep) ---"
python3 -u train.py --use_dcsr_v2 \
    --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.1 \
    --dcsr_v2_loss_type normalized_mse --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/a5_v2_very_high" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# A6: v2 Wasserstein + dual
echo "--- [A6] v2 Wasserstein + Dual (shape=0.1, decor=0.05, 10ep) ---"
python3 -u train.py --use_dcsr_v2 \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05 \
    --dcsr_v2_loss_type wasserstein --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/a6_v2_wass" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# A7: v2 Alpha Regression + dual
echo "--- [A7] v2 Alpha Regression + Dual (shape=0.1, decor=0.05, 10ep) ---"
python3 -u train.py --use_dcsr_v2 \
    --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05 \
    --dcsr_v2_loss_type alpha_regression --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/a7_v2_alpha_reg" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# A8: DeCov baseline (for fair comparison)
echo "--- [A8] DeCov baseline (10ep) ---"
python3 -u train.py --use_decov --decov_gamma 0.05 \
    --epochs 10 --output_dir "$OUTDIR/a8_decov_baseline" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# A9: v2 Shape-only (no dual, normalized_mse, high gamma)
echo "--- [A9] v2 Shape-only (shape=0.5, no dual, 10ep) ---"
python3 -u train.py --use_dcsr_v2 \
    --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.0 \
    --dcsr_v2_loss_type normalized_mse \
    --epochs 10 --output_dir "$OUTDIR/a9_v2_shape_only" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo ""
echo "===== Phase A Complete ====="

# =====================================================================
# Phase B: Low-Data Regime (most promising for DCSR advantage)
# =====================================================================

echo ""
echo "===== Phase B: Low-Data Regime (10ep each) ====="

# Use the best v2 config from Phase A (we'll test multiple)
for FRAC in 0.05 0.10 0.25; do
    echo "--- [B] Data=${FRAC} - Baseline ---"
    python3 -u train.py --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/b_lowdata_${FRAC}_baseline" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

    echo "--- [B] Data=${FRAC} - DeCov ---"
    python3 -u train.py --use_decov --decov_gamma 0.05 --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/b_lowdata_${FRAC}_decov" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

    echo "--- [B] Data=${FRAC} - v2 Dual (shape=0.2, decor=0.1) ---"
    python3 -u train.py --use_dcsr_v2 \
        --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
        --dcsr_v2_loss_type normalized_mse --dcsr_v2_use_dual \
        --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/b_lowdata_${FRAC}_v2" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

    echo "--- [B] Data=${FRAC} - v2 Dual High (shape=0.5, decor=0.1) ---"
    python3 -u train.py --use_dcsr_v2 \
        --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.1 \
        --dcsr_v2_loss_type normalized_mse --dcsr_v2_use_dual \
        --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/b_lowdata_${FRAC}_v2_high" --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"
done

echo ""
echo "======================================"
echo "All v2 Experiments DONE"
echo "End time: $(date)"
echo "======================================"

# =====================================================================
# Summary: Collect results
# =====================================================================
echo ""
echo "===== Results Summary ====="
for dir in "$OUTDIR"/*/; do
    name=$(basename "$dir")
    if [ -f "$dir/tensorboard" ]; then
        # Try to extract best val acc from the last epoch log
        echo "$name: (check tensorboard)"
    fi
done
