"""Ablation study runner for DCSR hyperparameter search.

Runs multiple training configurations sequentially and summarizes results.

Usage:
    python run_ablation.py                    # Full ablation (default)
    python run_ablation.py --epochs 3         # Quick ablation
    python run_ablation.py --quick            # Minimal 2-epoch ablation
"""

import subprocess
import sys
import json
import os
from dataclasses import dataclass
from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent


@dataclass
class AblationConfig:
    name: str
    epochs: int
    batch_size: int
    use_dcsr: bool
    dcsr_gamma: float = 0.0
    dcsr_top_k: int = 128
    dcsr_warmup_epochs: int = 0


def get_ablation_configs(epochs: int = 5, batch_size: int = 128) -> list[AblationConfig]:
    """Define the ablation configurations."""
    configs = [
        # Baseline
        AblationConfig(name="baseline", epochs=epochs, batch_size=batch_size, use_dcsr=False),

        # Gamma sweep (main ablation)
        AblationConfig(name="gamma_0.001", epochs=epochs, batch_size=batch_size,
                       use_dcsr=True, dcsr_gamma=0.001),
        AblationConfig(name="gamma_0.005", epochs=epochs, batch_size=batch_size,
                       use_dcsr=True, dcsr_gamma=0.005),
        AblationConfig(name="gamma_0.01", epochs=epochs, batch_size=batch_size,
                       use_dcsr=True, dcsr_gamma=0.01),
        AblationConfig(name="gamma_0.05", epochs=epochs, batch_size=batch_size,
                       use_dcsr=True, dcsr_gamma=0.05),

        # Warmup ablation (gamma=0.01 with warmup)
        AblationConfig(name="gamma_0.01_warmup3", epochs=epochs, batch_size=batch_size,
                       use_dcsr=True, dcsr_gamma=0.01, dcsr_warmup_epochs=3),
        AblationConfig(name="gamma_0.05_warmup3", epochs=epochs, batch_size=batch_size,
                       use_dcsr=True, dcsr_gamma=0.05, dcsr_warmup_epochs=3),

        # Top-K ablation (with best gamma candidate)
        AblationConfig(name="gamma_0.01_topk32", epochs=epochs, batch_size=batch_size,
                       use_dcsr=True, dcsr_gamma=0.01, dcsr_top_k=32),
        AblationConfig(name="gamma_0.01_topk64", epochs=epochs, batch_size=batch_size,
                       use_dcsr=True, dcsr_gamma=0.01, dcsr_top_k=64),
    ]
    return configs


def run_config(cfg: AblationConfig, output_base: str) -> dict:
    """Run a single training configuration and return results."""
    output_dir = os.path.join(output_base, cfg.name)

    cmd = [
        sys.executable, str(EXPERIMENT_DIR / "train.py"),
        "--epochs", str(cfg.epochs),
        "--batch_size", str(cfg.batch_size),
        "--output_dir", output_dir,
        "--seed", "42",
    ]

    if cfg.use_dcsr:
        cmd.extend([
            "--use_dcsr",
            "--dcsr_gamma", str(cfg.dcsr_gamma),
            "--dcsr_top_k", str(cfg.dcsr_top_k),
            "--dcsr_warmup_epochs", str(cfg.dcsr_warmup_epochs),
        ])

    print(f"\n{'='*60}")
    print(f"Running: {cfg.name}")
    print(f"  DCSR: {'ON' if cfg.use_dcsr else 'OFF'}")
    if cfg.use_dcsr:
        print(f"  gamma={cfg.dcsr_gamma}, top_k={cfg.dcsr_top_k}, warmup={cfg.dcsr_warmup_epochs}")
    print(f"  epochs={cfg.epochs}, batch_size={cfg.batch_size}")
    print(f"{'='*60}")

    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(EXPERIMENT_DIR))

    # Parse the summary from stdout
    info = {
        "name": cfg.name,
        "use_dcsr": cfg.use_dcsr,
        "dcsr_gamma": cfg.dcsr_gamma,
        "dcsr_top_k": cfg.dcsr_top_k,
        "dcsr_warmup_epochs": cfg.dcsr_warmup_epochs,
        "exit_code": result.returncode,
        "best_val_acc": 0.0,
        "final_val_acc": 0.0,
        "final_val_loss": 0.0,
        "final_train_acc": 0.0,
    }

    # Extract metrics from stdout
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
    """Print a formatted summary table of all ablation results."""
    print("\n\n" + "=" * 80)
    print("ABLATION STUDY RESULTS")
    print("=" * 80)

    # Header
    print(f"{'Config':<25} {'DCSR':>5} {'Gamma':>8} {'Top-K':>6} {'Warmup':>7} {'BestAcc':>8} {'ValAcc':>8} {'ValLoss':>8}")
    print("-" * 80)

    for r in sorted(results, key=lambda x: x["best_val_acc"], reverse=True):
        dcsr = "ON" if r["use_dcsr"] else "OFF"
        gamma = f"{r['dcsr_gamma']:.4f}" if r["use_dcsr"] else "-"
        topk = str(r["dcsr_top_k"]) if r["use_dcsr"] else "-"
        warmup = str(r["dcsr_warmup_epochs"]) if r["use_dcsr"] else "-"
        print(
            f"{r['name']:<25} {dcsr:>5} {gamma:>8} {topk:>6} {warmup:>7} "
            f"{r['best_val_acc']:>7.2f}% {r['final_val_acc']:>7.2f}% {r['final_val_loss']:>8.4f}"
        )

    print("=" * 80)

    # Best config
    best = max(results, key=lambda x: x["best_val_acc"])
    print(f"\nBest config: {best['name']} (Val Acc: {best['best_val_acc']:.2f}%)")

    return best


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DCSR Ablation Study")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs per config")
    parser.add_argument("--batch_size", type=int, default=128, help="Batch size")
    parser.add_argument("--output_base", type=str, default="./outputs/ablation",
                        help="Base output directory")
    parser.add_argument("--quick", action="store_true", help="Run minimal 2-epoch ablation")
    args = parser.parse_args()

    if args.quick:
        args.epochs = 2

    configs = get_ablation_configs(epochs=args.epochs, batch_size=args.batch_size)

    print(f"Running ablation study: {len(configs)} configurations, {args.epochs} epochs each")
    print(f"Estimated time: ~{len(configs) * args.epochs * 4:.0f} minutes")

    results = []
    for cfg in configs:
        info = run_config(cfg, args.output_base)
        results.append(info)

    best = print_summary(results)

    # Save results
    results_path = os.path.join(args.output_base, "ablation_results.json")
    os.makedirs(args.output_base, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")
