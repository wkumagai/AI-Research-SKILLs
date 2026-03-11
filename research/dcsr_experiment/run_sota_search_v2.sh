#!/bin/bash
# DCSR v2 SOTA Search - FIXED (dual objective enabled by default)
# Strategy: 2-epoch rapid screening → 10-epoch confirmation → low-data regime
set -e
cd "$(dirname "$0")"

OUTDIR="./outputs/sota_v2"
mkdir -p "$OUTDIR"

echo "======================================"
echo "DCSR v2 SOTA Search (Fixed)"
echo "Output: $OUTDIR"
echo "Start time: $(date)"
echo "======================================"

# =====================================================================
# Round 1: Rapid Screening (2ep each, ~12 min each on MPS)
# NOTE: --use_dcsr_v2 now correctly keeps dual objective ON by default
# =====================================================================

echo ""
echo "===== Round 1: 2-Epoch Screening ====="

# DeCov baseline (target to beat)
echo "[R1-1] DeCov (gamma=0.05, 2ep)"
python3 -u train.py --use_decov --decov_gamma 0.05 \
    --epochs 2 --output_dir "$OUTDIR/r1_decov" --seed 42 2>&1 | tee "$OUTDIR/r1_decov.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# v2 with dual objective (default ON) - vary gamma_shape and gamma_decor
echo "[R1-2] v2 (s=0.1, d=0.05, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.1_d0.05" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.1_d0.05.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R1-3] v2 (s=0.2, d=0.05, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.05 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.2_d0.05" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.2_d0.05.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R1-4] v2 (s=0.1, d=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.1 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.1_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.1_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R1-5] v2 (s=0.2, d=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.2_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.2_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R1-6] v2 (s=0.5, d=0.05, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.05 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.5_d0.05" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.5_d0.05.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R1-7] v2 (s=0.5, d=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.1 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s0.5_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s0.5_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R1-8] v2 (s=1.0, d=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 1.0 --dcsr_v2_gamma_decor 0.1 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_s1.0_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_s1.0_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# Pure decorrelation (no spectral shape, shape=0.0)
echo "[R1-9] v2 decor-only (s=0.0, d=0.05, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.0 --dcsr_v2_gamma_decor 0.05 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_decor_only_0.05" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_decor_only_0.05.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R1-10] v2 decor-only (s=0.0, d=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.0 --dcsr_v2_gamma_decor 0.1 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_decor_only_0.1" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_decor_only_0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# v2 + DropPath
echo "[R1-11] v2 + DropPath (s=0.2, d=0.1, dp=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --drop_path_rate 0.1 \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_droppath" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_droppath.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# v2 Wasserstein
echo "[R1-12] v2 Wasserstein (s=0.2, d=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --dcsr_v2_loss_type wasserstein \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_wass" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_wass.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# v2 Alpha Regression
echo "[R1-13] v2 AlphaReg (s=0.2, d=0.1, 2ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --dcsr_v2_loss_type alpha_regression \
    --epochs 2 --output_dir "$OUTDIR/r1_v2_areg" --seed 42 2>&1 | tee "$OUTDIR/r1_v2_areg.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo ""
echo "===== Round 1 Summary ====="
for log in "$OUTDIR"/r1_*.log; do
    name=$(basename "$log" .log | sed 's/^r1_//')
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    printf "  %-30s %s\n" "$name" "$acc"
done | sort -t: -k2 -rn

# =====================================================================
# Round 2: 10-Epoch Confirmation
# =====================================================================

echo ""
echo "===== Round 2: 10-Epoch Confirmation ====="

echo "[R2-0] DeCov (gamma=0.05, 10ep)"
python3 -u train.py --use_decov --decov_gamma 0.05 \
    --epochs 10 --output_dir "$OUTDIR/r2_decov" --seed 42 2>&1 | tee "$OUTDIR/r2_decov.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R2-0b] CovReg (gamma=0.04, 10ep)"
python3 -u train.py --use_covreg --covreg_gamma 0.04 \
    --epochs 10 --output_dir "$OUTDIR/r2_covreg" --seed 42 2>&1 | tee "$OUTDIR/r2_covreg.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R2-1] v2 (s=0.1, d=0.05, 10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.1 --dcsr_v2_gamma_decor 0.05 \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_s0.1_d0.05" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_s0.1_d0.05.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R2-2] v2 (s=0.2, d=0.1, 10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_s0.2_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_s0.2_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R2-3] v2 (s=0.5, d=0.1, 10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.1 \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_s0.5_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_s0.5_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R2-4] v2 (s=1.0, d=0.1, 10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 1.0 --dcsr_v2_gamma_decor 0.1 \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_s1.0_d0.1" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_s1.0_d0.1.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "[R2-5] v2 + DropPath (s=0.2, d=0.1, dp=0.1, 10ep)"
python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
    --drop_path_rate 0.1 \
    --epochs 10 --output_dir "$OUTDIR/r2_v2_droppath" --seed 42 2>&1 | tee "$OUTDIR/r2_v2_droppath.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo ""
echo "===== Round 2 Summary ====="
for log in "$OUTDIR"/r2_*.log; do
    name=$(basename "$log" .log | sed 's/^r2_//')
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    printf "  %-30s %s\n" "$name" "$acc"
done | sort -t: -k2 -rn

# =====================================================================
# Round 3: Low-Data Regime (DCSR's strongest scenario)
# =====================================================================

echo ""
echo "===== Round 3: Low-Data Regime (10ep) ====="

for FRAC in 0.05 0.10 0.25; do
    echo "[R3-${FRAC}] Baseline"
    python3 -u train.py --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/r3_${FRAC}_baseline" --seed 42 2>&1 | tee "$OUTDIR/r3_${FRAC}_baseline.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

    echo "[R3-${FRAC}] DeCov"
    python3 -u train.py --use_decov --decov_gamma 0.05 --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/r3_${FRAC}_decov" --seed 42 2>&1 | tee "$OUTDIR/r3_${FRAC}_decov.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

    echo "[R3-${FRAC}] v2 (s=0.2, d=0.1)"
    python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 \
        --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/r3_${FRAC}_v2_s0.2" --seed 42 2>&1 | tee "$OUTDIR/r3_${FRAC}_v2_s0.2.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

    echo "[R3-${FRAC}] v2 high (s=0.5, d=0.1)"
    python3 -u train.py --use_dcsr_v2 --dcsr_v2_gamma_shape 0.5 --dcsr_v2_gamma_decor 0.1 \
        --data_fraction $FRAC \
        --epochs 10 --output_dir "$OUTDIR/r3_${FRAC}_v2_s0.5" --seed 42 2>&1 | tee "$OUTDIR/r3_${FRAC}_v2_s0.5.log" | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"
done

echo ""
echo "===== Round 3 Summary ====="
for log in "$OUTDIR"/r3_*.log; do
    name=$(basename "$log" .log | sed 's/^r3_//')
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    printf "  %-30s %s\n" "$name" "$acc"
done | sort -t'_' -k1,1 -k3

echo ""
echo "======================================"
echo "ALL EXPERIMENTS COMPLETE"
echo "End time: $(date)"
echo "======================================"

echo ""
echo "========== FULL RESULTS SUMMARY =========="
echo ""
echo "Round 1 (2ep screening):"
for log in "$OUTDIR"/r1_*.log; do
    name=$(basename "$log" .log | sed 's/^r1_//')
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    printf "  %-35s %s\n" "$name" "$acc"
done
echo ""
echo "Round 2 (10ep confirmation):"
for log in "$OUTDIR"/r2_*.log; do
    name=$(basename "$log" .log | sed 's/^r2_//')
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    printf "  %-35s %s\n" "$name" "$acc"
done
echo ""
echo "Round 3 (low-data):"
for log in "$OUTDIR"/r3_*.log; do
    name=$(basename "$log" .log | sed 's/^r3_//')
    acc=$(grep "Best Val Acc:" "$log" 2>/dev/null | tail -1 | sed 's/.*Best Val Acc: *//')
    printf "  %-35s %s\n" "$name" "$acc"
done
