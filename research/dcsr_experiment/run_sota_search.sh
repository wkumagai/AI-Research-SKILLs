#!/bin/bash
# DCSR v2 SOTA Search - Prioritized, efficient experiment design
# Strategy: 2-epoch rapid screening → 10-epoch confirmation on best configs
set -e
cd "$(dirname "$0")"

OUTDIR="./outputs/sota_search"
mkdir -p "$OUTDIR"

echo "======================================"
echo "DCSR v2 SOTA Search"
echo "Output: $OUTDIR"
echo "Start time: $(date)"
echo "======================================"

# Helper function to extract best val acc
extract_best() {
    grep "Best Val Acc:" "$1" 2>/dev/null | tail -1 | awk '{print $NF}'
}

# =====================================================================
# Round 1: Rapid Screening (2ep each, ~12 min each on MPS)
# Goal: Find the v2 configuration that best competes with DeCov
# =====================================================================

echo ""
echo "===== Round 1: 2-Epoch Screening ====="

# DeCov baseline (the target to beat: 51.1% at 10ep)
echo "[R1-1] DeCov (gamma=0.05, 2ep)"
python3 -u train.py --use_decov --decov_gamma 0.05 \
    --epochs 2 --output_dir "$OUTDIR/r1_decov" --seed 42 2>&1 | tee "$OUTDIR/r1_decov.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

# v2 configs: vary shape/decor balance
echo "[R1-2] v2 shape=0.1, decor=0.05 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05 --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.1_d0.05" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.1_d0.05.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R1-3] v2 shape=0.2, decor=0.05 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.05 --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.2_d0.05" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.2_d0.05.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R1-4] v2 shape=0.1, decor=0.1 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.1_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.1_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R1-5] v2 shape=0.2, decor=0.1 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.2_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.2_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R1-6] v2 shape=0.5, decor=0.05 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.05 --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.5_d0.05" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.5_d0.05.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R1-7] v2 shape=0.5, decor=0.1 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.5_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.5_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R1-8] v2 shape=1.0, decor=0.1 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 1.0 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s1.0_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s1.0_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

# v2 with Wasserstein loss
echo "[R1-9] v2 Wasserstein shape=0.2, decor=0.1 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --dcsr_v2_loss_type wasserstein --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_wass_s0.2_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_wass_s0.2_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

# v2 with alpha regression
echo "[R1-10] v2 AlphaReg shape=0.2, decor=0.1 (2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --dcsr_v2_loss_type alpha_regression --dcsr_v2_use_dual \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_areg_s0.2_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_areg_s0.2_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

# v2 + DropPath combination
echo "[R1-11] v2 + DropPath (shape=0.2, decor=0.1, dp=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --drop_path_rate 0.1 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_droppath" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_droppath.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

# v2 + Label Smoothing combination
echo "[R1-12] v2 + LS (shape=0.2, decor=0.1, ls=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --use_label_smoothing --label_smoothing 0.1 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_ls" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_ls.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo ""
echo "===== Round 1 Results ====="
for log in "$OUTDIR"/r1_*.log; do
    name=$(basename "$log" .log)
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    echo "$name: $acc"
done

# =====================================================================
# Round 2: 10-Epoch Confirmation (top 3 v2 configs from Round 1 + DeCov)
# =====================================================================

echo ""
echo "===== Round 2: 10-Epoch Confirmation (top configs) ====="

# Always run DeCov for fair comparison
echo "[R2-0] DeCov (gamma=0.05, 10ep)"
python3 -u train.py --use_decov --decov_gamma 0.05 \
    --epochs 10 --output_dir "$OUTDIR/r2_decov_10ep" --seed 42 2>&1 | tee "$OUTDIR/r2_decov_10ep.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

# CovReg for fair comparison
echo "[R2-0b] CovReg (gamma=0.04, 10ep)"
python3 -u train.py --use_covreg --covreg_gamma 0.04 \
    --epochs 10 --output_dir "$OUTDIR/r2_covreg_10ep" --seed 42 2>&1 | tee "$OUTDIR/r2_covreg_10ep.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

# Run promising v2 configs for 10ep (manually selecting likely winners based on plan analysis)
echo "[R2-1] v2 shape=0.2, decor=0.1 (10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_s0.2_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_s0.2_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R2-2] v2 shape=0.5, decor=0.1 (10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_s0.5_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_s0.5_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R2-3] v2 shape=1.0, decor=0.1 (10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 1.0 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_s1.0_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_s1.0_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo "[R2-4] v2 + DropPath (shape=0.2, decor=0.1, dp=0.1, 10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
    --drop_path_rate 0.1 \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_droppath" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_droppath.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

echo ""
echo "===== Round 2 Results ====="
for log in "$OUTDIR"/r2_*.log; do
    name=$(basename "$log" .log)
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    echo "$name: $acc"
done

# =====================================================================
# Round 3: Low-Data Regime (5%, 10% CIFAR-100) - DCSR's strongest scenario
# =====================================================================

echo ""
echo "===== Round 3: Low-Data Regime ====="

for FRAC in 0.05 0.10 0.25; do
    echo "[R3] Data=${FRAC} - Baseline (10ep)"
    python3 -u train.py --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/r3_${FRAC}_baseline" --seed 42 2>&1 | tee "$OUTDIR/r3_${FRAC}_baseline.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

    echo "[R3] Data=${FRAC} - DeCov (10ep)"
    python3 -u train.py --use_decov --decov_gamma 0.05 --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/r3_${FRAC}_decov" --seed 42 2>&1 | tee "$OUTDIR/r3_${FRAC}_decov.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

    echo "[R3] Data=${FRAC} - v2 (shape=0.2, decor=0.1, 10ep)"
    python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
        --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/r3_${FRAC}_v2" --seed 42 2>&1 | tee "$OUTDIR/r3_${FRAC}_v2.log" | grep -E "^(Epoch|TRAINING|Best|Final)"

    echo "[R3] Data=${FRAC} - v2 high (shape=0.5, decor=0.1, 10ep)"
    python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_use_dual \
        --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/r3_${FRAC}_v2_high" --seed 42 2>&1 | tee "$OUTDIR/r3_${FRAC}_v2_high.log" | grep -E "^(Epoch|TRAINING|Best|Final)"
done

echo ""
echo "===== Round 3 Results ====="
for log in "$OUTDIR"/r3_*.log; do
    name=$(basename "$log" .log)
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    echo "$name: $acc"
done

echo ""
echo "======================================"
echo "ALL EXPERIMENTS COMPLETE"
echo "End time: $(date)"
echo "======================================"

echo ""
echo "===== FULL RESULTS SUMMARY ====="
echo ""
echo "--- Round 1 (2ep screening) ---"
for log in "$OUTDIR"/r1_*.log; do
    name=$(basename "$log" .log)
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    echo "  $name: $acc"
done
echo ""
echo "--- Round 2 (10ep confirmation) ---"
for log in "$OUTDIR"/r2_*.log; do
    name=$(basename "$log" .log)
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    echo "  $name: $acc"
done
echo ""
echo "--- Round 3 (low-data) ---"
for log in "$OUTDIR"/r3_*.log; do
    name=$(basename "$log" .log)
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    echo "  $name: $acc"
done
