"""Baseline comparison runner for DCSR experiment.

Runs all baseline regularization methods and DCSR configurations
sequentially, then summarizes results in a sorted table.

Usage:
    python run_baselines.py                    # Full run (10 epochs)
    python run_baselines.py --quick            # Minimal 2-epoch run
    python run_baselines.py --medium           # Medium 5-epoch run
    python run_baselines.py --epochs 20        # Custom epoch count
    python run_baselines.py --skip baseline_ce,wd_0.01  # Resume, skipping done configs
"""

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent


@dataclass
class BaselineConfig:
    name: str
    epochs: int
    batch_size: int = 128
    weight_decay: float = 1e-4
    # DCSR
    use_dcsr: bool = False
    dcsr_gamma: float = 0.05
    # Label smoothing
    use_label_smoothing: bool = False
    label_smoothing: float = 0.1
    # DropPath
    drop_path_rate: float = 0.0
    # Spectral Norm
    use_spectral_norm: bool = False
    # DeCov
    use_decov: bool = False
    decov_gamma: float = 0.05
    # CovReg
    use_covreg: bool = False
    covreg_gamma: float = 0.04
    # Mixup
    use_mixup: bool = False
    mixup_alpha: float = 0.2
    # CutMix
    use_cutmix: bool = False
    cutmix_alpha: float = 1.0


def get_baseline_configs(epochs: int) -> list[BaselineConfig]:
    """Define all baseline and DCSR comparison configurations."""
    return [
        # Controls
        BaselineConfig(name="baseline_ce", epochs=epochs),
        # Tier 1: Standard regularization
        BaselineConfig(name="label_smooth_0.1", epochs=epochs,
                       use_label_smoothing=True, label_smoothing=0.1),
        BaselineConfig(name="droppath_0.1", epochs=epochs, drop_path_rate=0.1),
        BaselineConfig(name="spectral_norm", epochs=epochs, use_spectral_norm=True),
        BaselineConfig(name="wd_0.01", epochs=epochs, weight_decay=0.01),
        BaselineConfig(name="wd_0.05", epochs=epochs, weight_decay=0.05),
        # Tier 2: Representation regularization
        BaselineConfig(name="decov_0.05", epochs=epochs,
                       use_decov=True, decov_gamma=0.05),
        BaselineConfig(name="covreg_0.04", epochs=epochs,
                       use_covreg=True, covreg_gamma=0.04),
        BaselineConfig(name="mixup_0.2", epochs=epochs,
                       use_mixup=True, mixup_alpha=0.2),
        BaselineConfig(name="cutmix_1.0", epochs=epochs,
                       use_cutmix=True, cutmix_alpha=1.0),
        # Our method
        BaselineConfig(name="dcsr_0.05", epochs=epochs,
                       use_dcsr=True, dcsr_gamma=0.05),
        # Combinations
        BaselineConfig(name="dcsr_ls", epochs=epochs,
                       use_dcsr=True, dcsr_gamma=0.05,
                       use_label_smoothing=True, label_smoothing=0.1),
        BaselineConfig(name="dcsr_droppath", epochs=epochs,
                       use_dcsr=True, dcsr_gamma=0.05, drop_path_rate=0.1),
    ]


def run_config(cfg: BaselineConfig, output_base: str) -> dict:
    """Run a single training configuration and return parsed results."""
    output_dir = os.path.join(output_base, cfg.name)

    cmd = [
        sys.executable, "-u", str(EXPERIMENT_DIR / "train.py"),
        "--epochs", str(cfg.epochs),
        "--batch_size", str(cfg.batch_size),
        "--weight_decay", str(cfg.weight_decay),
        "--output_dir", output_dir,
        "--seed", "42",
    ]

    # Bool flags: only add when True
    if cfg.use_dcsr:
        cmd.extend(["--use_dcsr", "--dcsr_gamma", str(cfg.dcsr_gamma)])
    if cfg.use_label_smoothing:
        cmd.extend(["--use_label_smoothing", "--label_smoothing", str(cfg.label_smoothing)])
    if cfg.use_spectral_norm:
        cmd.append("--use_spectral_norm")
    if cfg.use_decov:
        cmd.extend(["--use_decov", "--decov_gamma", str(cfg.decov_gamma)])
    if cfg.use_covreg:
        cmd.extend(["--use_covreg", "--covreg_gamma", str(cfg.covreg_gamma)])
    if cfg.use_mixup:
        cmd.extend(["--use_mixup", "--mixup_alpha", str(cfg.mixup_alpha)])
    if cfg.use_cutmix:
        cmd.extend(["--use_cutmix", "--cutmix_alpha", str(cfg.cutmix_alpha)])

    # Float with threshold: only add if non-zero
    if cfg.drop_path_rate > 0:
        cmd.extend(["--drop_path_rate", str(cfg.drop_path_rate)])

    print(f"\n{'='*60}")
    print(f"Running: {cfg.name}")
    print(f"  epochs={cfg.epochs}, batch_size={cfg.batch_size}, wd={cfg.weight_decay}")
    active = []
    if cfg.use_dcsr:
        active.append(f"DCSR(gamma={cfg.dcsr_gamma})")
    if cfg.use_label_smoothing:
        active.append(f"LabelSmooth({cfg.label_smoothing})")
    if cfg.drop_path_rate > 0:
        active.append(f"DropPath({cfg.drop_path_rate})")
    if cfg.use_spectral_norm:
        active.append("SpectralNorm")
    if cfg.use_decov:
        active.append(f"DeCov(gamma={cfg.decov_gamma})")
    if cfg.use_covreg:
        active.append(f"CovReg(gamma={cfg.covreg_gamma})")
    if cfg.use_mixup:
        active.append(f"Mixup(alpha={cfg.mixup_alpha})")
    if cfg.use_cutmix:
        active.append(f"CutMix(alpha={cfg.cutmix_alpha})")
    if active:
        print(f"  Methods: {', '.join(active)}")
    else:
        print("  Methods: CrossEntropy only (baseline)")
    print(f"{'='*60}")

    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(EXPERIMENT_DIR))

    # Parse metrics from stdout (same pattern as run_ablation.py)
    info = {
        "name": cfg.name,
        "weight_decay": cfg.weight_decay,
        "exit_code": result.returncode,
        "best_val_acc": 0.0,
        "final_val_acc": 0.0,
        "final_val_loss": 0.0,
    }

    for line in result.stdout.split("\n"):
        if "Best Val Acc:" in line:
            try:
                info["best_val_acc"] = float(line.split(":")[1].strip().replace("%", ""))
            except (ValueError, IndexError):
                pass
        elif "Final Val Acc:" in line:
            try:
                info["final_val_acc"] = float(line.split(":")[1].strip().replace("%", ""))
            except (ValueError, IndexError):
                pass
        elif "Final Val Loss:" in line:
            try:
                info["final_val_loss"] = float(line.split(":")[1].strip())
            except (ValueError, IndexError):
                pass

    if result.returncode != 0:
        print(f"  FAILED (exit code {result.returncode})")
        print(f"  stderr: {result.stderr[-500:]}")
    else:
        print(f"  Best Val Acc: {info['best_val_acc']:.2f}%")

    return info


def print_summary(results: list[dict]):
    """Print a formatted summary table sorted by best_val_acc descending."""
    print("\n\n" + "=" * 80)
    print("BASELINE COMPARISON RESULTS")
    print("=" * 80)

    # Header
    print(f"{'Config':<22} {'BestAcc':>8} {'FinalAcc':>9} {'FinalLoss':>10} {'Status':>8}")
    print("-" * 80)

    for r in sorted(results, key=lambda x: x["best_val_acc"], reverse=True):
        status = "OK" if r["exit_code"] == 0 else "FAIL"
        print(
            f"{r['name']:<22} "
            f"{r['best_val_acc']:>7.2f}% "
            f"{r['final_val_acc']:>8.2f}% "
            f"{r['final_val_loss']:>10.4f} "
            f"{status:>8}"
        )

    print("=" * 80)

    successful = [r for r in results if r["exit_code"] == 0]
    if successful:
        best = max(successful, key=lambda x: x["best_val_acc"])
        print(f"\nBest config: {best['name']} (Best Val Acc: {best['best_val_acc']:.2f}%)")
    else:
        print("\nNo successful runs.")
        best = None

    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DCSR Baseline Comparison Runner")
    parser.add_argument("--epochs", type=int, default=10, help="Epochs per config (default: 10)")
    parser.add_argument("--quick", action="store_true", help="Run minimal 2-epoch comparison")
    parser.add_argument("--medium", action="store_true", help="Run medium 5-epoch comparison")
    parser.add_argument("--output_dir", type=str, default="./outputs/baselines",
                        help="Base output directory")
    parser.add_argument("--skip", type=str, default="",
                        help="Comma-separated config names to skip (for resuming)")
    args = parser.parse_args()

    if args.quick:
        args.epochs = 2
    elif args.medium:
        args.epochs = 5

    skip_names = set(s.strip() for s in args.skip.split(",") if s.strip())

    configs = get_baseline_configs(epochs=args.epochs)
    run_configs = [c for c in configs if c.name not in skip_names]

    if skip_names:
        skipped = [c.name for c in configs if c.name in skip_names]
        print(f"Skipping {len(skipped)} config(s): {', '.join(skipped)}")

    print(f"Running baseline comparison: {len(run_configs)} configurations, {args.epochs} epochs each")
    print(f"Estimated time: ~{len(run_configs) * args.epochs * 4:.0f} minutes")

    results = []
    for i, cfg in enumerate(run_configs, 1):
        print(f"\n[{i}/{len(run_configs)}] Starting {cfg.name}...")
        info = run_config(cfg, args.output_dir)
        results.append(info)

    best = print_summary(results)

    # Save results JSON
    os.makedirs(args.output_dir, exist_ok=True)
    results_path = os.path.join(args.output_dir, "baseline_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
