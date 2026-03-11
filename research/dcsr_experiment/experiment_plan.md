# DCSR v2 Comprehensive Experiment Execution Plan

Generated: 2026-03-11
Based on: `instruction1.txt` (DCSR v2 paper revision specification)

---

## 0. Executive Summary

This plan distributes experiments across 6 A40 GPU pods (48 GB VRAM each) to run in parallel.
Total estimated training runs: **304** (plus corruption evaluations on Pod 6).
Estimated wall-clock time per pod: 12-36 hours depending on run count and data fraction.

### Current State of Completed Experiments

Seed 0 is complete for:
- EXP-1 (low-data): 6 fractions x 4 methods = 24 runs (all seed 0)
- EXP-2 (long-tail): 3 IFs x 4 methods = 12 runs (all seed 0)
- EXP-3 (corruption): 4 methods = 4 training runs (all seed 0) + corruption eval
- Exception: `exp1_lowdata/vit_tiny/1pct/baseline/seed_1` also exists

Total completed: 41 runs. Seeds 1 and 2 are almost entirely missing.

---

## 1. Common Configuration (All Pods)

```yaml
# Default training config (matches best_configs.yaml)
training:
  optimizer: AdamW
  lr: 1e-3
  weight_decay: 1e-4
  scheduler: CosineAnnealingLR (T_max=epochs)
  batch_size: 128
  epochs: 30
  val_split: 0.1
  num_workers: 4
  amp: false   # not yet implemented in train.py; leave as-is

model:
  model_name: vit_tiny_patch16_224
  num_classes: 100  # auto-set from dataset

dcsr_v2_default:
  gamma_shape: 0.2
  gamma_decor: 0.1
  loss_type: normalized_mse
  use_dual: true
  alpha_warmup: 1000
  dim_buffer: 4
```

### Common CLI Base

```bash
COMMON="--model_name vit_tiny_patch16_224 --dataset cifar100 --epochs 30 --batch_size 128 --lr 0.001 --weight_decay 0.0001 --val_split 0.1"
```

### Method Argument Templates (Currently Supported)

```bash
BASELINE=""
DECOV="--use_decov --decov_gamma 0.05"
VCREG="--use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05"
DCSR_V2="--use_dcsr_v2 --dcsr_v2_loss_type normalized_mse --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1"
```

---

## 2. Implementation Gap Analysis

### Currently Supported by train.py

| Feature | CLI Flag | Status |
|---|---|---|
| ERM (baseline) | (no flags) | SUPPORTED |
| DeCov | `--use_decov --decov_gamma 0.05` | SUPPORTED |
| VCReg | `--use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05` | SUPPORTED |
| DCSR v2 (normalized_mse) | `--use_dcsr_v2 --dcsr_v2_loss_type normalized_mse ...` | SUPPORTED |
| DCSR v2 (kl_eig) | `--use_dcsr_v2 --dcsr_v2_loss_type kl_eig ...` | SUPPORTED |
| DCSR v2 (stein_diag) | `--use_dcsr_v2 --dcsr_v2_loss_type stein_diag ...` | SUPPORTED |
| DCSR v2 (stein) | `--use_dcsr_v2 --dcsr_v2_loss_type stein ...` | SUPPORTED |
| DCSR v2 (gaussian_kl) | `--use_dcsr_v2 --dcsr_v2_loss_type gaussian_kl ...` | SUPPORTED |
| Label Smoothing | `--use_label_smoothing --label_smoothing 0.1` | SUPPORTED |
| DropPath | `--drop_path_rate 0.1` | SUPPORTED |
| Mixup | `--use_mixup --mixup_alpha 0.2` | SUPPORTED |
| CutMix | `--use_cutmix --cutmix_alpha 1.0` | SUPPORTED |
| Low-data | `--data_fraction 0.1` | SUPPORTED |
| Long-tail | `--imbalance_factor 100` | SUPPORTED |
| Corruption eval | `eval_corruption.py` | SUPPORTED |

### [NEEDS IMPLEMENTATION] -- New Features Required

| Feature | Proposed CLI Flag | Pod | Priority | Description |
|---|---|---|---|---|
| **RandAugment** | `--use_randaugment --randaugment_n 2 --randaugment_m 9` | Pod 2 | HIGH | Add `torchvision.transforms.RandAugment` to train transform pipeline. Insert before ToTensor in `build_dataloaders()`. ~15 lines of code. |
| **SAM optimizer** | `--use_sam --sam_rho 0.05` | Pod 2 | HIGH | Replace AdamW with SAM(AdamW) wrapper. Requires a `SAM` class (~40 lines) that does 2-step optimization (ascent + descent). Well-known implementation pattern. |
| **Strong recipe combo** | `--use_mixup --use_cutmix --use_randaugment` | Pod 2 | HIGH | Mixup + CutMix already work independently. Need logic to randomly choose one per batch (50/50). CutMix+Mixup combo typically picks one per batch. ~10 lines in `train_one_epoch`. |
| **Shape-only DCSR** | `--dcsr_v2_gamma_decor 0.0` | Pod 3 | SUPPORTED | Already works: set gamma_decor=0 to disable decorrelation term. No code change needed. |
| **Decor-only** | `--dcsr_v2_gamma_shape 0.0 --dcsr_v2_gamma_decor 0.1` | Pod 3 | NEEDS VERIFICATION | Should work if DCSRv2Loss gracefully handles gamma_shape=0. **Verify that the loss still applies decorrelation when gamma_shape=0.** May need a small fix in `forward()`. |
| **Fixed alpha (no TwoNN)** | `--dcsr_v2_fixed_alpha 1.5` | Pod 3 | NEEDS IMPLEMENTATION | New Config field `dcsr_v2_fixed_alpha: float = 0.0` (0=use TwoNN dynamic). In DCSRv2Loss, bypass `_estimate_intrinsic_dim` and `_get_scheduled_alpha` when fixed_alpha > 0. ~15 lines. |
| **Shuffled alpha** | `--dcsr_v2_alpha_mode shuffled` | Pod 3 | NEEDS IMPLEMENTATION | New Config field `dcsr_v2_alpha_mode: str = "dynamic"` with options: "dynamic" (TwoNN), "fixed", "shuffled", "random". For "shuffled", draw alpha from a fixed pool each epoch. ~20 lines. |
| **Random alpha** | `--dcsr_v2_alpha_mode random --dcsr_v2_alpha_range_lo 1.0 --dcsr_v2_alpha_range_hi 2.5` | Pod 3 | NEEDS IMPLEMENTATION | Extend alpha_mode: uniform random from [lo, hi] each step. ~10 additional lines. |
| **Target spectrum shapes** | `--dcsr_v2_target_shape flat` | Pod 4 | NEEDS IMPLEMENTATION | New Config field `dcsr_v2_target_shape: str = "power_law"` with options: "power_law" (default), "flat", "exponential", "random_monotone". Override the target eigenvalue construction in DCSRv2Loss.forward(). ~40 lines. |
| **LDAM-DRW loss** | `--use_ldam_drw` | Pod 5 | NEEDS IMPLEMENTATION | New loss module `src/ldam_loss.py`. LDAM = Large-margin loss with deferred re-weighting. ~80 lines. Classic implementation: class-dependent margin + DRW schedule. |
| **Balanced Softmax** | `--use_balanced_softmax` | Pod 5 | NEEDS IMPLEMENTATION | New loss module `src/balanced_softmax.py`. Adds log(class_freq) bias to logits before softmax. ~30 lines. |
| **Logit Adjustment** | `--use_logit_adjustment --logit_adj_tau 1.0` | Pod 5 | NEEDS IMPLEMENTATION | Very similar to Balanced Softmax. Subtracts `tau * log(class_prior)` from logits. ~30 lines. |
| **cRT (classifier re-training)** | `--use_crt --crt_epochs 10` | Pod 5 | NEEDS IMPLEMENTATION | Two-stage training: (1) train full model normally, (2) freeze backbone, re-initialize + retrain classifier with class-balanced sampling for `crt_epochs`. ~60 lines in train.py main loop. |
| **Gradient norm logging** | `--log_grad_norm` | Pod 3,4 | NEEDS IMPLEMENTATION | Log gradient L2 norm per step. ~10 lines in `train_one_epoch`. Useful for stability analysis. |
| **Condition number logging** | `--log_condition_number` | Pod 4 | NEEDS IMPLEMENTATION | Log condition number of covariance matrix from features. ~15 lines in `train_one_epoch`. |

### Implementation Priority Order

1. **RandAugment** -- easy, widely needed (Pod 2)
2. **SAM optimizer** -- straightforward, Pod 2 only
3. **Fixed/shuffled/random alpha modes** -- Pod 3 alpha ablation
4. **Target spectrum shapes** -- Pod 4 target ablation
5. **LDAM-DRW** -- Pod 5 long-tail baselines
6. **Balanced Softmax** -- Pod 5, trivial
7. **Logit Adjustment** -- Pod 5, trivial
8. **cRT** -- Pod 5, moderate complexity
9. **Gradient norm / condition number logging** -- Pod 3/4, nice to have

**Estimated total implementation effort**: 4-6 hours for one developer.

---

## 3. Data Requirements (All Pods)

All pods need identical data:

| Dataset | Download Method | Size | Notes |
|---|---|---|---|
| CIFAR-100 | `torchvision.datasets.CIFAR100(download=True)` | ~170 MB | Auto-downloaded on first run |
| CIFAR-100-C | `zenodo.org/records/3555552` | ~2.7 GB | Downloaded by `eval_corruption.py` on first use |

Storage per pod: ~10 GB for data + results + checkpoints.

### Pod Setup Script (Common)

```bash
#!/usr/bin/env bash
# setup_pod.sh -- Run once per pod after uploading codebase
set -euo pipefail

# Install dependencies
pip install torch torchvision timm wandb tensorboard matplotlib numpy tqdm pyyaml scikit-learn

# Pre-download CIFAR-100
python -c "from torchvision.datasets import CIFAR100; CIFAR100(root='./data', train=True, download=True); CIFAR100(root='./data', train=False, download=True)"

# Verify GPU
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"none\"}')"

echo "Pod setup complete."
```

---

## 4. Pod 1: 3-Seed Re-Evaluation of Existing Experiments

### Purpose
Complete seeds 1 and 2 for EXP-1, EXP-2, EXP-3 to get mean +/- std for all existing results.

### Run Count
- EXP-1: 6 fractions x 4 methods x 2 seeds = 48 runs
- EXP-2: 3 IFs x 4 methods x 2 seeds = 24 runs
- EXP-3: 4 methods x 2 seeds = 8 training runs (corruption eval handled by Pod 6)
- **Total: 80 training runs**

### Estimated GPU Hours
- Per run: ~12 min (100% data) to ~3 min (1% data), average ~8 min
- Total: 80 x 8 min = ~640 min = **~11 hours**

### Shell Script

```bash
#!/usr/bin/env bash
# run_pod1_3seed_reeval.sh
# Pod 1: Complete seeds 1,2 for EXP-1, EXP-2, EXP-3
set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=30
BATCH_SIZE=128
MODEL=vit_tiny_patch16_224
DATASET=cifar100

TOTAL=0; SKIPPED=0; FAILED=0

run_if_needed() {
    local tag="$1"; shift
    local outdir="$1"; shift
    TOTAL=$((TOTAL + 1))
    if [[ -f "${outdir}/metrics.json" ]]; then
        echo "SKIP: ${tag}"; SKIPPED=$((SKIPPED + 1)); return 0
    fi
    echo "=========================================="; echo "RUN [${TOTAL}]: ${tag}"
    mkdir -p "${outdir}"
    if python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/stdout.log"; then
        echo "DONE: ${tag}"
    else
        echo "FAILED: ${tag}"; FAILED=$((FAILED + 1))
    fi
}

# Method templates
baseline_args=""
decov_args="--use_decov --decov_gamma 0.05"
vcreg_args="--use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05"
dcsr_v2_args="--use_dcsr_v2 --dcsr_v2_loss_type normalized_mse --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1"
common="--model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --val_split 0.1"

# ============================================================
# EXP-1: Low-data (seeds 1,2 only)
# ============================================================
echo "=== EXP-1: LOW-DATA LABEL EFFICIENCY (seeds 1,2) ==="
for seed in 1 2; do
    for frac in 0.01 0.02 0.05 0.10 0.20 1.0; do
        if [[ "$frac" == "1.0" ]]; then frac_label="100pct"
        else pct=$(echo "$frac * 100" | bc | sed 's/\.00$//'); frac_label="${pct}pct"; fi

        for method in baseline decov vcreg dcsr_v2; do
            tag="exp1/vit_tiny/${frac_label}/${method}/seed_${seed}"
            outdir="results/exp1_lowdata/vit_tiny/${frac_label}/${method}/seed_${seed}"
            case "$method" in
                baseline) method_args="" ;;
                decov)    method_args="${decov_args}" ;;
                vcreg)    method_args="${vcreg_args}" ;;
                dcsr_v2)  method_args="${dcsr_v2_args}" ;;
            esac
            run_if_needed "${tag}" "${outdir}" ${common} --seed "${seed}" --data_fraction "${frac}" ${method_args}
        done
    done
done

# ============================================================
# EXP-2: Long-tail (seeds 1,2 only)
# ============================================================
echo "=== EXP-2: LONG-TAIL (seeds 1,2) ==="
for seed in 1 2; do
    for imb in 10 50 100; do
        for method in baseline decov vcreg dcsr_v2; do
            tag="exp2/vit_tiny/imb_${imb}/${method}/seed_${seed}"
            outdir="results/exp2_longtail/vit_tiny/imb_${imb}/${method}/seed_${seed}"
            case "$method" in
                baseline) method_args="" ;;
                decov)    method_args="${decov_args}" ;;
                vcreg)    method_args="${vcreg_args}" ;;
                dcsr_v2)  method_args="${dcsr_v2_args}" ;;
            esac
            run_if_needed "${tag}" "${outdir}" ${common} --seed "${seed}" --imbalance_factor "${imb}" ${method_args}
        done
    done
done

# ============================================================
# EXP-3: Corruption training (seeds 1,2 only)
# Note: corruption EVAL is handled by Pod 6
# ============================================================
echo "=== EXP-3: CORRUPTION TRAINING (seeds 1,2) ==="
for seed in 1 2; do
    for method in baseline decov vcreg dcsr_v2; do
        tag="exp3/vit_tiny/${method}/seed_${seed}"
        outdir="results/exp3_corruption/vit_tiny/${method}/seed_${seed}"

        # Reuse EXP-1 100% checkpoint if available
        exp1_ckpt="results/exp1_lowdata/vit_tiny/100pct/${method}/seed_${seed}/best_model.pt"
        if [[ -f "${outdir}/metrics.json" ]]; then
            echo "SKIP: ${tag}"; SKIPPED=$((SKIPPED + 1)); TOTAL=$((TOTAL + 1)); continue
        elif [[ -f "${exp1_ckpt}" ]]; then
            echo "REUSE: ${tag} <- ${exp1_ckpt}"
            mkdir -p "${outdir}"
            cp "${exp1_ckpt}" "${outdir}/best_model.pt"
            exp1_dir="results/exp1_lowdata/vit_tiny/100pct/${method}/seed_${seed}"
            [[ -f "${exp1_dir}/metrics.json" ]] && cp "${exp1_dir}/metrics.json" "${outdir}/"
            [[ -f "${exp1_dir}/config.yaml" ]] && cp "${exp1_dir}/config.yaml" "${outdir}/"
            TOTAL=$((TOTAL + 1)); continue
        fi

        case "$method" in
            baseline) method_args="" ;;
            decov)    method_args="${decov_args}" ;;
            vcreg)    method_args="${vcreg_args}" ;;
            dcsr_v2)  method_args="${dcsr_v2_args}" ;;
        esac
        run_if_needed "${tag}" "${outdir}" ${common} --seed "${seed}" ${method_args}
    done
done

echo ""
echo "============================================================"
echo "POD 1 COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
```

---

## 5. Pod 2: Strong Recipe Baselines (Section 4.1)

### Purpose
Show DCSR improvement is not explained by training recipe improvements alone.
Show DCSR can be stacked on top of strong recipes.

### Methods
1. ERM (baseline)
2. ERM + Label Smoothing (ls=0.1)
3. ERM + Mixup (alpha=0.2)
4. ERM + CutMix (alpha=1.0)
5. ERM + RandAugment (N=2, M=9) **[NEEDS IMPLEMENTATION]**
6. ERM + DropPath (rate=0.1)
7. ERM + SAM (rho=0.05) **[NEEDS IMPLEMENTATION]**
8. Strong Recipe (Mixup + CutMix + RandAugment) **[NEEDS IMPLEMENTATION: combo logic]**
9. Strong Recipe + DCSR v2

### Run Count
- 9 methods x 2 data fractions (1.0, 0.1) x 3 seeds = 54 runs

### Estimated GPU Hours
- Per run: ~8 min (100% data), ~4 min (10% data), average ~6 min
- SAM runs take ~1.5x longer (double forward pass): adjust 7 runs x 1.5 = +3.5 runs
- Total: ~57.5 equivalent runs x 6 min = ~345 min = **~6 hours**

### Implementation Notes

**RandAugment** -- Add to `build_dataloaders()`:
```python
# In Config:
use_randaugment: bool = False
randaugment_n: int = 2
randaugment_m: int = 9

# In build_dataloaders(), before ToTensor:
if cfg.use_randaugment:
    train_transform_list.insert(-2, transforms.RandAugment(num_ops=cfg.randaugment_n, magnitude=cfg.randaugment_m))
```

**SAM** -- New file `src/sam.py` (~40 lines):
```python
class SAM(torch.optim.Optimizer):
    """Sharpness-Aware Minimization wrapper."""
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        self.base_optimizer = base_optimizer(params, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.rho = rho

    @torch.no_grad()
    def first_step(self):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                e_w = p.grad / (grad_norm + 1e-12) * self.rho
                p.add_(e_w)
                self.state[p]["e_w"] = e_w

    @torch.no_grad()
    def second_step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.sub_(self.state[p]["e_w"])
        self.base_optimizer.step()

    def _grad_norm(self):
        norms = [p.grad.norm(2) for group in self.param_groups for p in group["params"] if p.grad is not None]
        return torch.stack(norms).norm(2)
```

Modify `train_one_epoch()` for SAM: do `loss.backward()`, `optimizer.first_step()`, re-forward, `loss.backward()`, `optimizer.second_step()`.

**Strong Recipe combo logic**: When both `use_mixup` and `use_cutmix` are True, randomly choose one per batch (50/50). This is the standard DeiT/timm approach.

### Shell Script

```bash
#!/usr/bin/env bash
# run_pod2_strong_recipe.sh
# Pod 2: Strong recipe baselines (Section 4.1)
# [REQUIRES: --use_randaugment, --use_sam implementations]
set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=30
BATCH_SIZE=128
MODEL=vit_tiny_patch16_224
DATASET=cifar100

TOTAL=0; SKIPPED=0; FAILED=0

run_if_needed() {
    local tag="$1"; shift
    local outdir="$1"; shift
    TOTAL=$((TOTAL + 1))
    if [[ -f "${outdir}/metrics.json" ]]; then
        echo "SKIP: ${tag}"; SKIPPED=$((SKIPPED + 1)); return 0
    fi
    echo "=========================================="; echo "RUN [${TOTAL}]: ${tag}"
    mkdir -p "${outdir}"
    if python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/stdout.log"; then
        echo "DONE: ${tag}"
    else
        echo "FAILED: ${tag}"; FAILED=$((FAILED + 1))
    fi
}

common="--model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --val_split 0.1"

# Method definitions
declare -A METHODS
METHODS[erm]=""
METHODS[erm_ls]="--use_label_smoothing --label_smoothing 0.1"
METHODS[erm_mixup]="--use_mixup --mixup_alpha 0.2"
METHODS[erm_cutmix]="--use_cutmix --cutmix_alpha 1.0"
METHODS[erm_randaug]="--use_randaugment --randaugment_n 2 --randaugment_m 9"
METHODS[erm_droppath]="--drop_path_rate 0.1"
METHODS[erm_sam]="--use_sam --sam_rho 0.05"
METHODS[strong_recipe]="--use_mixup --mixup_alpha 0.2 --use_cutmix --cutmix_alpha 1.0 --use_randaugment --randaugment_n 2 --randaugment_m 9"
METHODS[strong_recipe_dcsr]="--use_mixup --mixup_alpha 0.2 --use_cutmix --cutmix_alpha 1.0 --use_randaugment --randaugment_n 2 --randaugment_m 9 --use_dcsr_v2 --dcsr_v2_loss_type normalized_mse --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1"

# Run all methods x fractions x seeds
for seed in 0 1 2; do
    for frac in 1.0 0.10; do
        if [[ "$frac" == "1.0" ]]; then frac_label="100pct"; else frac_label="10pct"; fi

        for method in erm erm_ls erm_mixup erm_cutmix erm_randaug erm_droppath erm_sam strong_recipe strong_recipe_dcsr; do
            tag="strong_recipe/${frac_label}/${method}/seed_${seed}"
            outdir="results/strong_recipe/vit_tiny/${frac_label}/${method}/seed_${seed}"
            run_if_needed "${tag}" "${outdir}" \
                ${common} --seed "${seed}" --data_fraction "${frac}" ${METHODS[$method]}
        done
    done
done

echo ""
echo "============================================================"
echo "POD 2 COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
```

---

## 6. Pod 3: Mechanism Ablation (Section 4.3) + Alpha Ablation (Section 4.4)

### Purpose
- Mechanism ablation: prove that both shape AND decorrelation are needed.
- Alpha ablation: prove that the specific power-law exponent matters.

### Part A: Mechanism Ablation (21 runs)

| # | Method | CLI Args | Notes |
|---|--------|----------|-------|
| 1 | Baseline (ERM) | (none) | |
| 2 | Decor-only | `--use_dcsr_v2 --dcsr_v2_gamma_shape 0.0 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type normalized_mse` | Verify gamma_shape=0 works |
| 3 | Shape-only | `--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.0 --dcsr_v2_loss_type normalized_mse` | |
| 4 | Full DCSR v2 | `--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type normalized_mse` | |
| 5 | Unified Gaussian-KL | `--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type gaussian_kl` | |
| 6 | KL-eig + decor | `--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type kl_eig` | |
| 7 | Stein_diag + decor | `--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type stein_diag` | |

- 7 methods x 3 seeds = **21 runs**

### Part B: Alpha Ablation (24 runs) -- **[NEEDS IMPLEMENTATION: alpha modes]**

| # | Setting | CLI Args (proposed) | Notes |
|---|---------|---------------------|-------|
| 1 | Fixed alpha=1.0 | `--use_dcsr_v2 ... --dcsr_v2_alpha_mode fixed --dcsr_v2_fixed_alpha 1.0` | |
| 2 | Fixed alpha=1.25 | `... --dcsr_v2_alpha_mode fixed --dcsr_v2_fixed_alpha 1.25` | |
| 3 | Fixed alpha=1.5 | `... --dcsr_v2_alpha_mode fixed --dcsr_v2_fixed_alpha 1.5` | |
| 4 | Fixed alpha=2.0 | `... --dcsr_v2_alpha_mode fixed --dcsr_v2_fixed_alpha 2.0` | |
| 5 | Fixed alpha=2.5 | `... --dcsr_v2_alpha_mode fixed --dcsr_v2_fixed_alpha 2.5` | |
| 6 | Dynamic TwoNN | `... --dcsr_v2_alpha_mode dynamic` | Default behavior |
| 7 | Shuffled alpha | `... --dcsr_v2_alpha_mode shuffled` | Shuffle epoch alphas |
| 8 | Random alpha [1.0, 2.5] | `... --dcsr_v2_alpha_mode random --dcsr_v2_alpha_range_lo 1.0 --dcsr_v2_alpha_range_hi 2.5` | |

- 8 settings x 3 seeds = **24 runs**

### Total for Pod 3: 45 runs

### Estimated GPU Hours
- Per run: ~10 min (full data, CIFAR-100)
- Total: 45 x 10 = 450 min = **~7.5 hours**

### Shell Script

```bash
#!/usr/bin/env bash
# run_pod3_mechanism_alpha.sh
# Pod 3: Mechanism ablation (4.3) + Alpha ablation (4.4)
# [REQUIRES: --dcsr_v2_alpha_mode, --dcsr_v2_fixed_alpha implementations]
set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=30
BATCH_SIZE=128
MODEL=vit_tiny_patch16_224
DATASET=cifar100
BASE_MECH="results/mechanism_ablation"
BASE_ALPHA="results/alpha_ablation"

TOTAL=0; SKIPPED=0; FAILED=0

run_if_needed() {
    local tag="$1"; shift
    local outdir="$1"; shift
    TOTAL=$((TOTAL + 1))
    if [[ -f "${outdir}/metrics.json" ]]; then
        echo "SKIP: ${tag}"; SKIPPED=$((SKIPPED + 1)); return 0
    fi
    echo "=========================================="; echo "RUN [${TOTAL}]: ${tag}"
    mkdir -p "${outdir}"
    if python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/stdout.log"; then
        echo "DONE: ${tag}"
    else
        echo "FAILED: ${tag}"; FAILED=$((FAILED + 1))
    fi
}

common="--model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --val_split 0.1"

# ============================================================
# Part A: Mechanism Ablation
# ============================================================
echo "=== MECHANISM ABLATION (Section 4.3) ==="

# Define methods
declare -A MECH_METHODS
MECH_METHODS[baseline]=""
MECH_METHODS[decor_only]="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.0 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type normalized_mse"
MECH_METHODS[shape_only]="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.0 --dcsr_v2_loss_type normalized_mse"
MECH_METHODS[dcsr_v2_full]="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type normalized_mse"
MECH_METHODS[gaussian_kl]="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type gaussian_kl"
MECH_METHODS[kl_eig_decor]="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type kl_eig"
MECH_METHODS[stein_diag_decor]="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type stein_diag"

for seed in 0 1 2; do
    for method in baseline decor_only shape_only dcsr_v2_full gaussian_kl kl_eig_decor stein_diag_decor; do
        tag="mech/${method}/seed_${seed}"
        outdir="${BASE_MECH}/vit_tiny/${method}/seed_${seed}"
        run_if_needed "${tag}" "${outdir}" ${common} --seed "${seed}" ${MECH_METHODS[$method]}
    done
done

# ============================================================
# Part B: Alpha Ablation
# [NEEDS IMPLEMENTATION: --dcsr_v2_alpha_mode, --dcsr_v2_fixed_alpha]
# ============================================================
echo "=== ALPHA ABLATION (Section 4.4) ==="

dcsr_base="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1 --dcsr_v2_loss_type normalized_mse"

for seed in 0 1 2; do
    # Fixed alpha values
    for alpha in 1.0 1.25 1.5 2.0 2.5; do
        alpha_label=$(echo "$alpha" | tr '.' 'p')
        tag="alpha/fixed_${alpha_label}/seed_${seed}"
        outdir="${BASE_ALPHA}/vit_tiny/fixed_${alpha_label}/seed_${seed}"
        run_if_needed "${tag}" "${outdir}" \
            ${common} --seed "${seed}" ${dcsr_base} \
            --dcsr_v2_alpha_mode fixed --dcsr_v2_fixed_alpha "${alpha}"
    done

    # Dynamic TwoNN (default)
    tag="alpha/dynamic_twonn/seed_${seed}"
    outdir="${BASE_ALPHA}/vit_tiny/dynamic_twonn/seed_${seed}"
    run_if_needed "${tag}" "${outdir}" \
        ${common} --seed "${seed}" ${dcsr_base} --dcsr_v2_alpha_mode dynamic

    # Shuffled
    tag="alpha/shuffled/seed_${seed}"
    outdir="${BASE_ALPHA}/vit_tiny/shuffled/seed_${seed}"
    run_if_needed "${tag}" "${outdir}" \
        ${common} --seed "${seed}" ${dcsr_base} --dcsr_v2_alpha_mode shuffled

    # Random
    tag="alpha/random/seed_${seed}"
    outdir="${BASE_ALPHA}/vit_tiny/random/seed_${seed}"
    run_if_needed "${tag}" "${outdir}" \
        ${common} --seed "${seed}" ${dcsr_base} \
        --dcsr_v2_alpha_mode random --dcsr_v2_alpha_range_lo 1.0 --dcsr_v2_alpha_range_hi 2.5
done

echo ""
echo "============================================================"
echo "POD 3 COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
```

---

## 7. Pod 4: Target Spectrum Ablation (Section 4.5) + Stability Analysis (Section 4.6)

### Purpose
- Target spectrum ablation: prove that the *shape* of the target spectrum matters, not just any regularization.
- Stability analysis: demonstrate that local second-order objectives are stable while unified methods are fragile.

### Part A: Target Spectrum Ablation (15 runs) -- **[NEEDS IMPLEMENTATION: --dcsr_v2_target_shape]**

| # | Shape | CLI Args (proposed) | Notes |
|---|-------|---------------------|-------|
| 1 | Flat (isotropic) | `--dcsr_v2_target_shape flat` | All target eigenvalues equal |
| 2 | Exponential decay | `--dcsr_v2_target_shape exponential` | target_i = exp(-i/K) |
| 3 | Random monotone | `--dcsr_v2_target_shape random_monotone` | Sorted random values |
| 4 | Power-law (fixed alpha=1.5) | `--dcsr_v2_target_shape power_law --dcsr_v2_alpha_mode fixed --dcsr_v2_fixed_alpha 1.5` | |
| 5 | Power-law (dynamic TwoNN) | `--dcsr_v2_target_shape power_law --dcsr_v2_alpha_mode dynamic` | Default |

- 5 shapes x 3 seeds = **15 runs**

### Target Spectrum Implementation

```python
# In DCSRv2Loss.forward(), replace target construction:
def _build_target(self, K, alpha_c, device, dtype):
    n = torch.arange(1, K + 1, device=device, dtype=dtype)
    if self.target_shape == "flat":
        return torch.ones(K, device=device, dtype=dtype)
    elif self.target_shape == "exponential":
        return torch.exp(-n / K)
    elif self.target_shape == "random_monotone":
        # Deterministic per K (seeded from K for reproducibility)
        g = torch.Generator(device=device)
        g.manual_seed(42 + K)
        vals = torch.rand(K, generator=g, device=device, dtype=dtype)
        vals, _ = vals.sort(descending=True)
        return vals
    else:  # "power_law" (default)
        return n.float() ** (-alpha_c)
```

### Part B: Stability Analysis (45 runs)

| # | Method | CLI Args | Batch Sizes |
|---|--------|----------|-------------|
| 1 | DCSR v2 (normalized_mse) | `--use_dcsr_v2 ... --dcsr_v2_loss_type normalized_mse` | 64, 128, 256 |
| 2 | KL-eig + decor | `... --dcsr_v2_loss_type kl_eig` | 64, 128, 256 |
| 3 | Stein_diag + decor | `... --dcsr_v2_loss_type stein_diag` | 64, 128, 256 |
| 4 | Gaussian-KL | `... --dcsr_v2_loss_type gaussian_kl` | 64, 128, 256 |
| 5 | Full Stein | `... --dcsr_v2_loss_type stein` | 64, 128, 256 |

- 5 methods x 3 batch sizes x 3 seeds = **45 runs**

### Additional Metrics for Stability

For the stability analysis, these runs should log:
- Gradient norm (needs `--log_grad_norm`) **[NEEDS IMPLEMENTATION]**
- NaN/divergence frequency (train.py should catch NaN loss and log it)
- Condition number of feature covariance **[NEEDS IMPLEMENTATION]**
- Runtime per epoch (already tracked via `elapsed_seconds`)

### Total for Pod 4: 60 runs

### Estimated GPU Hours
- Per run: ~8-12 min depending on batch size
- Average: ~10 min
- Total: 60 x 10 = 600 min = **~10 hours**

### Shell Script

```bash
#!/usr/bin/env bash
# run_pod4_target_stability.sh
# Pod 4: Target spectrum ablation (4.5) + Stability analysis (4.6)
# [REQUIRES: --dcsr_v2_target_shape implementation]
# [REQUIRES: --dcsr_v2_alpha_mode, --dcsr_v2_fixed_alpha implementations]
set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=30
MODEL=vit_tiny_patch16_224
DATASET=cifar100
BASE_TARGET="results/target_ablation"
BASE_STAB="results/stability_analysis"

TOTAL=0; SKIPPED=0; FAILED=0

run_if_needed() {
    local tag="$1"; shift
    local outdir="$1"; shift
    TOTAL=$((TOTAL + 1))
    if [[ -f "${outdir}/metrics.json" ]]; then
        echo "SKIP: ${tag}"; SKIPPED=$((SKIPPED + 1)); return 0
    fi
    echo "=========================================="; echo "RUN [${TOTAL}]: ${tag}"
    mkdir -p "${outdir}"
    if python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/stdout.log"; then
        echo "DONE: ${tag}"
    else
        echo "FAILED: ${tag}"; FAILED=$((FAILED + 1))
    fi
}

dcsr_base="--use_dcsr_v2 --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1"

# ============================================================
# Part A: Target Spectrum Ablation
# ============================================================
echo "=== TARGET SPECTRUM ABLATION (Section 4.5) ==="

for seed in 0 1 2; do
    # 1. Flat
    tag="target/flat/seed_${seed}"
    outdir="${BASE_TARGET}/vit_tiny/flat/seed_${seed}"
    run_if_needed "${tag}" "${outdir}" \
        --model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size 128 --val_split 0.1 \
        --seed "${seed}" ${dcsr_base} --dcsr_v2_loss_type normalized_mse \
        --dcsr_v2_target_shape flat

    # 2. Exponential
    tag="target/exponential/seed_${seed}"
    outdir="${BASE_TARGET}/vit_tiny/exponential/seed_${seed}"
    run_if_needed "${tag}" "${outdir}" \
        --model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size 128 --val_split 0.1 \
        --seed "${seed}" ${dcsr_base} --dcsr_v2_loss_type normalized_mse \
        --dcsr_v2_target_shape exponential

    # 3. Random monotone
    tag="target/random_monotone/seed_${seed}"
    outdir="${BASE_TARGET}/vit_tiny/random_monotone/seed_${seed}"
    run_if_needed "${tag}" "${outdir}" \
        --model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size 128 --val_split 0.1 \
        --seed "${seed}" ${dcsr_base} --dcsr_v2_loss_type normalized_mse \
        --dcsr_v2_target_shape random_monotone

    # 4. Power-law fixed alpha=1.5
    tag="target/power_law_fixed/seed_${seed}"
    outdir="${BASE_TARGET}/vit_tiny/power_law_fixed/seed_${seed}"
    run_if_needed "${tag}" "${outdir}" \
        --model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size 128 --val_split 0.1 \
        --seed "${seed}" ${dcsr_base} --dcsr_v2_loss_type normalized_mse \
        --dcsr_v2_target_shape power_law --dcsr_v2_alpha_mode fixed --dcsr_v2_fixed_alpha 1.5

    # 5. Power-law dynamic TwoNN
    tag="target/power_law_dynamic/seed_${seed}"
    outdir="${BASE_TARGET}/vit_tiny/power_law_dynamic/seed_${seed}"
    run_if_needed "${tag}" "${outdir}" \
        --model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size 128 --val_split 0.1 \
        --seed "${seed}" ${dcsr_base} --dcsr_v2_loss_type normalized_mse \
        --dcsr_v2_target_shape power_law --dcsr_v2_alpha_mode dynamic
done

# ============================================================
# Part B: Stability Analysis
# ============================================================
echo "=== STABILITY ANALYSIS (Section 4.6) ==="

declare -A STAB_METHODS
STAB_METHODS[dcsr_v2]="${dcsr_base} --dcsr_v2_loss_type normalized_mse"
STAB_METHODS[kl_eig]="${dcsr_base} --dcsr_v2_loss_type kl_eig"
STAB_METHODS[stein_diag]="${dcsr_base} --dcsr_v2_loss_type stein_diag"
STAB_METHODS[gaussian_kl]="${dcsr_base} --dcsr_v2_loss_type gaussian_kl"
STAB_METHODS[stein_full]="${dcsr_base} --dcsr_v2_loss_type stein"

for seed in 0 1 2; do
    for bs in 64 128 256; do
        for method in dcsr_v2 kl_eig stein_diag gaussian_kl stein_full; do
            tag="stab/${method}/bs_${bs}/seed_${seed}"
            outdir="${BASE_STAB}/vit_tiny/${method}/bs_${bs}/seed_${seed}"
            run_if_needed "${tag}" "${outdir}" \
                --model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size "${bs}" --val_split 0.1 \
                --seed "${seed}" ${STAB_METHODS[$method]}
        done
    done
done

echo ""
echo "============================================================"
echo "POD 4 COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
```

---

## 8. Pod 5: Long-Tail Specialized Baselines (Section 4.2)

### Purpose
Show DCSR is effective even against purpose-built long-tail methods.
Show DCSR can complement them (LDAM-DRW+DCSR, BalancedSoftmax+DCSR).

### Methods

| # | Method | CLI Args | Needs Implementation? |
|---|--------|----------|----------------------|
| 1 | ERM | (none) | SUPPORTED |
| 2 | DeCov | `--use_decov ...` | SUPPORTED |
| 3 | VCReg | `--use_vcreg ...` | SUPPORTED |
| 4 | DCSR v2 | `--use_dcsr_v2 ...` | SUPPORTED |
| 5 | LDAM-DRW | `--use_ldam_drw` | **[NEEDS IMPLEMENTATION]** |
| 6 | Balanced Softmax | `--use_balanced_softmax` | **[NEEDS IMPLEMENTATION]** |
| 7 | Logit Adjustment | `--use_logit_adjustment --logit_adj_tau 1.0` | **[NEEDS IMPLEMENTATION]** |
| 8 | cRT | `--use_crt --crt_epochs 10` | **[NEEDS IMPLEMENTATION]** |
| 9 | BalancedSoftmax + DCSR | `--use_balanced_softmax --use_dcsr_v2 ...` | **[NEEDS IMPLEMENTATION]** |
| 10 | LDAM-DRW + DCSR | `--use_ldam_drw --use_dcsr_v2 ...` | **[NEEDS IMPLEMENTATION]** |

### Run Count
- 10 methods x 3 IFs (10, 50, 100) x 3 seeds = 90 runs

### Estimated GPU Hours
- Per run: ~8 min (long-tail subsampling reduces data, so slightly faster)
- cRT runs have extra stage: ~12 min each (9 x 3 x 3 = 27 cRT runs at +4 min each)
- Total: (81 x 8) + (9 x 12) = 648 + 108 = 756 min = **~13 hours**

### Implementation Notes

**LDAM-DRW** (`src/ldam_loss.py`):
```python
class LDAMLoss(nn.Module):
    """Large Margin with Deferred Re-Weighting."""
    def __init__(self, cls_num_list, max_m=0.5, s=30, drw_start_epoch=15):
        # m_j = C / n_j^(1/4), clamped to max_m
        # DRW: uniform weights until drw_start_epoch, then per-class weights
        ...
```

Requires passing `lt_class_counts` to the loss function. The counts are already computed
in `build_dataloaders()` and available in `train()`. Wire them through.

**Balanced Softmax** (`src/balanced_softmax.py`):
```python
class BalancedSoftmaxLoss(nn.Module):
    def __init__(self, cls_num_list):
        self.log_prior = torch.log(torch.tensor(cls_num_list) / sum(cls_num_list))

    def forward(self, logits, labels):
        adjusted = logits + self.log_prior.to(logits.device)
        return F.cross_entropy(adjusted, labels)
```

**Logit Adjustment** (`src/logit_adjustment.py`):
```python
class LogitAdjustmentLoss(nn.Module):
    def __init__(self, cls_num_list, tau=1.0):
        self.bias = tau * torch.log(torch.tensor(cls_num_list) / sum(cls_num_list))

    def forward(self, logits, labels):
        adjusted = logits - self.bias.to(logits.device)
        return F.cross_entropy(adjusted, labels)
```

**cRT**:
Two-phase approach. After the normal training loop completes:
1. Freeze all parameters except the final classifier (linear layer).
2. Re-initialize the classifier weights.
3. Train for `crt_epochs` with class-balanced sampling.

This can be implemented as a post-training phase inside `train()`.

### Shell Script

```bash
#!/usr/bin/env bash
# run_pod5_longtail.sh
# Pod 5: Long-tail specialized baselines (Section 4.2)
# [REQUIRES: --use_ldam_drw, --use_balanced_softmax, --use_logit_adjustment, --use_crt]
set -euo pipefail
cd "$(dirname "$0")"

EPOCHS=30
BATCH_SIZE=128
MODEL=vit_tiny_patch16_224
DATASET=cifar100
BASE="results/longtail_baselines"

TOTAL=0; SKIPPED=0; FAILED=0

run_if_needed() {
    local tag="$1"; shift
    local outdir="$1"; shift
    TOTAL=$((TOTAL + 1))
    if [[ -f "${outdir}/metrics.json" ]]; then
        echo "SKIP: ${tag}"; SKIPPED=$((SKIPPED + 1)); return 0
    fi
    echo "=========================================="; echo "RUN [${TOTAL}]: ${tag}"
    mkdir -p "${outdir}"
    if python3 train.py "$@" --output_dir "${outdir}" 2>&1 | tee "${outdir}/stdout.log"; then
        echo "DONE: ${tag}"
    else
        echo "FAILED: ${tag}"; FAILED=$((FAILED + 1))
    fi
}

common="--model_name ${MODEL} --dataset ${DATASET} --epochs ${EPOCHS} --batch_size ${BATCH_SIZE} --val_split 0.1"

dcsr_base="--use_dcsr_v2 --dcsr_v2_loss_type normalized_mse --dcsr_v2_gamma_shape 0.2 --dcsr_v2_gamma_decor 0.1"

# Method definitions
declare -A METHODS
METHODS[erm]=""
METHODS[decov]="--use_decov --decov_gamma 0.05"
METHODS[vcreg]="--use_vcreg --vcreg_gamma_var 0.05 --vcreg_gamma_cov 0.05"
METHODS[dcsr_v2]="${dcsr_base}"
METHODS[ldam_drw]="--use_ldam_drw"
METHODS[balanced_softmax]="--use_balanced_softmax"
METHODS[logit_adjustment]="--use_logit_adjustment --logit_adj_tau 1.0"
METHODS[crt]="--use_crt --crt_epochs 10"
METHODS[balanced_softmax_dcsr]="--use_balanced_softmax ${dcsr_base}"
METHODS[ldam_drw_dcsr]="--use_ldam_drw ${dcsr_base}"

for seed in 0 1 2; do
    for imb in 10 50 100; do
        for method in erm decov vcreg dcsr_v2 ldam_drw balanced_softmax logit_adjustment crt balanced_softmax_dcsr ldam_drw_dcsr; do
            tag="lt/${method}/imb_${imb}/seed_${seed}"
            outdir="${BASE}/vit_tiny/imb_${imb}/${method}/seed_${seed}"
            run_if_needed "${tag}" "${outdir}" \
                ${common} --seed "${seed}" --imbalance_factor "${imb}" ${METHODS[$method]}
        done
    done
done

echo ""
echo "============================================================"
echo "POD 5 COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
```

---

## 9. Pod 6: Corruption Evaluation

### Purpose
Run `eval_corruption.py` on all trained models that need corruption robustness evaluation.

### Dependencies
- Primary: Pod 1 (EXP-3 training for seeds 1,2). Pod 6 should start after Pod 1 finishes EXP-3.
- Secondary: Seed 0 corruption eval is mostly complete.

### What To Evaluate

1. **EXP-3 seeds 1,2** from Pod 1 (8 checkpoints: 4 methods x 2 seeds)
2. **EXP-3 seed 0** (if not already evaluated -- 4 checkpoints)
3. **Strong recipe models** from Pod 2 (if time permits, select best performers)
4. **Mechanism ablation models** from Pod 3 (if time permits)

### Primary Run Count
- EXP-3: 4 methods x 3 seeds = 12 evaluations (seed 0 already done = 4 skipped)
- Each corruption eval: ~15 min (19 corruption types x 5 severity levels)
- Total: 8 new evals x 15 min = **~2 hours** (primary)

### Shell Script

```bash
#!/usr/bin/env bash
# run_pod6_corruption_eval.sh
# Pod 6: Corruption evaluation
# Dependencies: Pod 1 must complete EXP-3 training first
set -euo pipefail
cd "$(dirname "$0")"

MODEL=vit_tiny_patch16_224
DATASET=cifar100
BASE="results/exp3_corruption"

TOTAL=0; SKIPPED=0; FAILED=0

eval_if_needed() {
    local tag="$1"
    local outdir="$2"
    local ckpt="$3"
    TOTAL=$((TOTAL + 1))

    if [[ -f "${outdir}/corruption_results.json" ]]; then
        echo "SKIP eval: ${tag}"; SKIPPED=$((SKIPPED + 1)); return 0
    fi
    if [[ ! -f "${ckpt}" ]]; then
        echo "NO CHECKPOINT: ${tag}"; return 0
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
}

# ============================================================
# Phase 1: EXP-3 (primary target)
# ============================================================
echo "=== EXP-3 CORRUPTION EVALUATION ==="
for seed in 0 1 2; do
    for method in baseline decov vcreg dcsr_v2; do
        tag="vit_tiny/${method}/seed_${seed}"
        outdir="${BASE}/${tag}"
        ckpt="${outdir}/best_model.pt"
        eval_if_needed "${tag}" "${outdir}" "${ckpt}"
    done
done

# ============================================================
# Phase 2: Strong recipe models (bonus -- if checkpoints available)
# ============================================================
echo "=== STRONG RECIPE CORRUPTION EVALUATION (bonus) ==="
SR_BASE="results/strong_recipe"
for seed in 0 1 2; do
    for method in erm strong_recipe strong_recipe_dcsr erm_sam; do
        for frac_label in 100pct; do
            tag="strong_recipe/${frac_label}/${method}/seed_${seed}"
            outdir="${SR_BASE}/vit_tiny/${frac_label}/${method}/seed_${seed}"
            ckpt="${outdir}/best_model.pt"
            if [[ -f "${ckpt}" ]]; then
                eval_if_needed "${tag}" "${outdir}" "${ckpt}"
            fi
        done
    done
done

# ============================================================
# Phase 3: Mechanism ablation models (bonus)
# ============================================================
echo "=== MECHANISM ABLATION CORRUPTION EVALUATION (bonus) ==="
MA_BASE="results/mechanism_ablation"
for seed in 0 1 2; do
    for method in baseline decor_only shape_only dcsr_v2_full; do
        tag="mech/${method}/seed_${seed}"
        outdir="${MA_BASE}/vit_tiny/${method}/seed_${seed}"
        ckpt="${outdir}/best_model.pt"
        if [[ -f "${ckpt}" ]]; then
            eval_if_needed "${tag}" "${outdir}" "${ckpt}"
        fi
    done
done

echo ""
echo "============================================================"
echo "POD 6 COMPLETE"
echo "  Total: ${TOTAL}  |  Skipped: ${SKIPPED}  |  Failed: ${FAILED}"
echo "============================================================"
```

---

## 10. Results Collection Script

After all pods complete, run this to aggregate results.

```python
#!/usr/bin/env python3
"""collect_all_results.py -- Aggregate results from all experiment pods into CSV files.

Usage:
    python collect_all_results.py --results_root ./results --output_dir ./collected_results
"""

import argparse
import csv
import json
import os
from pathlib import Path
from collections import defaultdict
import numpy as np


def collect_metrics(results_root: str) -> list[dict]:
    """Walk results directory and collect all metrics.json files."""
    records = []
    for root, dirs, files in os.walk(results_root):
        if "metrics.json" in files:
            with open(os.path.join(root, "metrics.json")) as f:
                metrics = json.load(f)
            # Parse path to extract metadata
            rel = os.path.relpath(root, results_root)
            parts = rel.split(os.sep)
            record = {
                "path": rel,
                "experiment": parts[0] if len(parts) > 0 else "",
                **metrics,
            }
            # Try to extract seed, method from config.yaml
            config_path = os.path.join(root, "config.yaml")
            if os.path.exists(config_path):
                import yaml
                with open(config_path) as f:
                    cfg = yaml.safe_load(f)
                record["seed"] = cfg.get("seed", "")
                record["data_fraction"] = cfg.get("data_fraction", 1.0)
                record["imbalance_factor"] = cfg.get("imbalance_factor", 0)
                record["model_name"] = cfg.get("model_name", "")
                record["batch_size"] = cfg.get("batch_size", 128)
            records.append(record)
    return records


def write_csv(records: list[dict], output_path: str):
    """Write records to CSV."""
    if not records:
        return
    # Collect all keys
    all_keys = set()
    for r in records:
        all_keys.update(r.keys())
    # Remove nested dicts
    skip_keys = {k for k in all_keys if any(isinstance(r.get(k), (dict, list)) for r in records)}
    keys = sorted(all_keys - skip_keys)

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow({k: r.get(k, "") for k in keys})
    print(f"Wrote {len(records)} records to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", default="./results")
    parser.add_argument("--output_dir", default="./collected_results")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    records = collect_metrics(args.results_root)
    print(f"Found {len(records)} experiment results")

    # All results
    write_csv(records, os.path.join(args.output_dir, "all_results.csv"))

    # Split by experiment group
    groups = defaultdict(list)
    for r in records:
        groups[r["experiment"]].append(r)

    for group_name, group_records in groups.items():
        write_csv(group_records, os.path.join(args.output_dir, f"{group_name}_results.csv"))

    # Print summary table (mean +/- std grouped by method)
    print("\n=== SUMMARY ===")
    for group_name, group_records in sorted(groups.items()):
        print(f"\n--- {group_name} ---")
        by_method = defaultdict(list)
        for r in group_records:
            method = r["path"].split(os.sep)[-2] if "seed" in r["path"] else r["path"]
            acc = r.get("best_val_acc", r.get("test_acc", 0))
            if acc:
                by_method[method].append(float(acc))
        for method, accs in sorted(by_method.items()):
            mean = np.mean(accs)
            std = np.std(accs) if len(accs) > 1 else 0
            print(f"  {method}: {mean*100:.2f} +/- {std*100:.2f} (n={len(accs)})")


if __name__ == "__main__":
    main()
```

---

## 11. GPU Hours and Cost Estimate

| Pod | Description | Runs | Est. Hours | Priority |
|-----|-------------|------|------------|----------|
| Pod 1 | 3-seed re-evaluation | 80 | ~11 | CRITICAL |
| Pod 2 | Strong recipe baselines | 54 | ~6 | HIGH |
| Pod 3 | Mechanism + Alpha ablation | 45 | ~7.5 | HIGH |
| Pod 4 | Target + Stability | 60 | ~10 | HIGH |
| Pod 5 | Long-tail baselines | 90 | ~13 | HIGH |
| Pod 6 | Corruption evaluation | ~20 | ~5 | MEDIUM (starts after Pod 1) |
| **Total** | | **349** | **~52.5** | |

At typical A40 pod pricing (~$1.10/hr), total cost: **~$58** per pod = **~$345 total**.

### Wall-Clock Timeline

```
Hour 0  ----+---- Pod 1 starts (re-eval)
            +---- Pod 2 starts (strong recipe) [requires new code]
            +---- Pod 3 starts (mechanism/alpha) [requires new code]
            +---- Pod 4 starts (target/stability) [requires new code]
            +---- Pod 5 starts (long-tail) [requires new code]
Hour 6  ---- Pod 2 complete
Hour 7  ---- Pod 3 complete
Hour 10 ---- Pod 4 complete
Hour 11 ---- Pod 1 complete
            +---- Pod 6 starts (corruption eval)
Hour 13 ---- Pod 5 complete
Hour 16 ---- Pod 6 complete
```

---

## 12. Pre-Launch Checklist

Before deploying to pods, complete the following:

### Code Changes (in priority order)

- [ ] **RandAugment support** -- add `use_randaugment`, `randaugment_n`, `randaugment_m` to Config; modify `build_dataloaders()`
- [ ] **SAM optimizer** -- new `src/sam.py`; modify optimizer construction in `train()` and training loop in `train_one_epoch()`
- [ ] **Mixup+CutMix combo** -- modify `train_one_epoch()` to randomly pick one per batch when both are enabled
- [ ] **Alpha modes** -- add `dcsr_v2_alpha_mode`, `dcsr_v2_fixed_alpha`, `dcsr_v2_alpha_range_lo/hi` to Config; modify DCSRv2Loss
- [ ] **Target spectrum shapes** -- add `dcsr_v2_target_shape` to Config; modify DCSRv2Loss.forward()
- [ ] **LDAM-DRW loss** -- new `src/ldam_loss.py`; wire into `train()` and `train_one_epoch()`
- [ ] **Balanced Softmax** -- new `src/balanced_softmax.py`; wire into train
- [ ] **Logit Adjustment** -- new `src/logit_adjustment.py`; wire into train
- [ ] **cRT (classifier re-training)** -- add post-training phase to `train()`
- [ ] **Gradient norm logging** -- add to `train_one_epoch()`
- [ ] **Verify decor-only** (gamma_shape=0) works correctly in DCSRv2Loss
- [ ] **Verify shape-only** (gamma_decor=0) works correctly in DCSRv2Loss

### Testing

- [ ] Smoke test each new feature with `--epochs 1` locally
- [ ] Verify skip-if-done logic works (run twice, second should skip)
- [ ] Verify seed determinism (same seed, same results)

### Pod Preparation

- [ ] Package codebase into tarball (excluding results/ and data/)
- [ ] Test `setup_pod.sh` on a fresh environment
- [ ] Pre-download CIFAR-100-C to avoid Pod 6 download delay
- [ ] Set up result sync (rsync/scp scripts to collect results after completion)

---

## 13. Result Directory Structure (After All Pods Complete)

```
results/
├── exp1_lowdata/                      # Pod 1
│   └── vit_tiny/
│       ├── 1pct/{baseline,decov,vcreg,dcsr_v2}/seed_{0,1,2}/
│       ├── 2pct/...
│       ├── 5pct/...
│       ├── 10pct/...
│       ├── 20pct/...
│       └── 100pct/...
├── exp2_longtail/                     # Pod 1
│   └── vit_tiny/
│       ├── imb_10/{baseline,decov,vcreg,dcsr_v2}/seed_{0,1,2}/
│       ├── imb_50/...
│       └── imb_100/...
├── exp3_corruption/                   # Pod 1 (train) + Pod 6 (eval)
│   └── vit_tiny/
│       └── {baseline,decov,vcreg,dcsr_v2}/seed_{0,1,2}/
├── strong_recipe/                     # Pod 2
│   └── vit_tiny/
│       ├── 100pct/{erm,erm_ls,erm_mixup,...,strong_recipe_dcsr}/seed_{0,1,2}/
│       └── 10pct/...
├── mechanism_ablation/                # Pod 3
│   └── vit_tiny/
│       └── {baseline,decor_only,shape_only,dcsr_v2_full,gaussian_kl,kl_eig_decor,stein_diag_decor}/seed_{0,1,2}/
├── alpha_ablation/                    # Pod 3
│   └── vit_tiny/
│       └── {fixed_1p0,fixed_1p25,...,dynamic_twonn,shuffled,random}/seed_{0,1,2}/
├── target_ablation/                   # Pod 4
│   └── vit_tiny/
│       └── {flat,exponential,random_monotone,power_law_fixed,power_law_dynamic}/seed_{0,1,2}/
├── stability_analysis/                # Pod 4
│   └── vit_tiny/
│       └── {dcsr_v2,kl_eig,stein_diag,gaussian_kl,stein_full}/bs_{64,128,256}/seed_{0,1,2}/
└── longtail_baselines/                # Pod 5
    └── vit_tiny/
        └── imb_{10,50,100}/{erm,decov,vcreg,dcsr_v2,ldam_drw,balanced_softmax,logit_adjustment,crt,balanced_softmax_dcsr,ldam_drw_dcsr}/seed_{0,1,2}/
```

Each leaf directory contains:
- `config.yaml` -- exact configuration used
- `metrics.json` -- final accuracy, F1, etc.
- `best_model.pt` -- best val checkpoint
- `final_model.pt` -- last epoch checkpoint
- `train_log.csv` -- per-epoch metrics
- `spectrum.npz` -- eigenvalue spectrum at end of training
- `tensorboard/` -- full training curves
- `stdout.log` -- console output
- `corruption_results.json` -- (only for models evaluated on CIFAR-100-C)

---

## 14. Mapping to Paper Tables

| Paper Table | Source Experiments | Primary Pod |
|---|---|---|
| Table A: Main classification | exp1_lowdata (100pct) | Pod 1 |
| Table B: Strong recipe | strong_recipe | Pod 2 |
| Table C: Mechanism ablation | mechanism_ablation | Pod 3 |
| Table D: Alpha ablation | alpha_ablation | Pod 3 |
| Table E: Target shape ablation | target_ablation | Pod 4 |
| Table F: Long-tail comparison | longtail_baselines + exp2_longtail | Pod 1 + Pod 5 |
| Table G: Corruption robustness | exp3_corruption | Pod 1 + Pod 6 |
| Fig: Low-data accuracy vs fraction | exp1_lowdata (all fractions) | Pod 1 |
| Fig: Long-tail accuracy vs IF | exp2_longtail | Pod 1 |
| Fig: Local vs unified stability | stability_analysis | Pod 4 |
| Fig: Alpha trajectory | alpha_ablation (dynamic_twonn) | Pod 3 |
| Fig: Learned vs target spectra | mechanism_ablation | Pod 3 |
