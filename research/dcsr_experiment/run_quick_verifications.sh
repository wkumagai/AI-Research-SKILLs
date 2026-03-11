#!/bin/bash
# Quick Verification Experiments - Sequential execution on MPS
# These use existing v1 code to validate hypotheses from DCSR_Paper_Plan.md
set -e
cd "$(dirname "$0")"

echo "======================================"
echo "DCSR Quick Verification Experiments"
echo "======================================"
echo "Start time: $(date)"
echo ""

# Quick Verification 1: Gamma sweep (10ep each)
echo "--- [1/7] Gamma=0.1 (10ep) ---"
python3 -u train.py --use_dcsr --dcsr_gamma 0.1 --epochs 10 \
    --output_dir ./outputs/qv_gamma_0.1 --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "--- [2/7] Gamma=0.2 (10ep) ---"
python3 -u train.py --use_dcsr --dcsr_gamma 0.2 --epochs 10 \
    --output_dir ./outputs/qv_gamma_0.2 --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "--- [3/7] Gamma=0.5 (10ep) ---"
python3 -u train.py --use_dcsr --dcsr_gamma 0.5 --epochs 10 \
    --output_dir ./outputs/qv_gamma_0.5 --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# Quick Verification 2: DCSR + DeCov combo (10ep)
echo "--- [4/7] DCSR+DeCov combo (10ep) ---"
python3 -u train.py --use_dcsr --dcsr_gamma 0.05 --use_decov --decov_gamma 0.05 \
    --epochs 10 --output_dir ./outputs/qv_dcsr_decov --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

# Quick Verification 3: 30-epoch comparison (key conditions only)
echo "--- [5/7] Baseline 30ep ---"
python3 -u train.py --epochs 30 --output_dir ./outputs/qv_30ep_baseline --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "--- [6/7] DeCov 30ep ---"
python3 -u train.py --use_decov --decov_gamma 0.05 --epochs 30 \
    --output_dir ./outputs/qv_30ep_decov --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo "--- [7/7] DCSR 30ep ---"
python3 -u train.py --use_dcsr --dcsr_gamma 0.05 --epochs 30 \
    --output_dir ./outputs/qv_30ep_dcsr --seed 42 2>&1 | grep -E "^(Epoch|TRAINING|Best|Final|Mode)"

echo ""
echo "======================================"
echo "All Quick Verification Experiments DONE"
echo "End time: $(date)"
echo "======================================"
