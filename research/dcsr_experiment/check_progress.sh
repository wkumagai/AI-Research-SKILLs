#!/usr/bin/env bash
# check_progress.sh — Show a summary table of all 24 experiments and their status
#
# Usage: bash check_progress.sh

BASE_OUTPUT="outputs/multi_arch"

COMPLETED=0
PENDING=0
TOTAL=0

# All 24 experiment tags
EXPERIMENTS=(
    # Phase 1: Cross-Architecture on CIFAR-100
    "vit_tiny_patch16_224_cifar100_baseline_frac1.0"
    "vit_tiny_patch16_224_cifar100_decov_frac1.0"
    "vit_tiny_patch16_224_cifar100_dcsr_v2_frac1.0"
    "vit_tiny_patch16_224_cifar100_baseline_frac0.1"
    "vit_tiny_patch16_224_cifar100_decov_frac0.1"
    "vit_tiny_patch16_224_cifar100_dcsr_v2_frac0.1"
    "resnet18_cifar100_baseline_frac1.0"
    "resnet18_cifar100_decov_frac1.0"
    "resnet18_cifar100_dcsr_v2_frac1.0"
    "resnet18_cifar100_baseline_frac0.1"
    "resnet18_cifar100_decov_frac0.1"
    "resnet18_cifar100_dcsr_v2_frac0.1"
    # Phase 2: Cross-Dataset
    "vit_tiny_patch16_224_cifar10_baseline_frac1.0"
    "vit_tiny_patch16_224_cifar10_decov_frac1.0"
    "vit_tiny_patch16_224_cifar10_dcsr_v2_frac1.0"
    "vit_tiny_patch16_224_stl10_baseline_frac1.0"
    "vit_tiny_patch16_224_stl10_decov_frac1.0"
    "vit_tiny_patch16_224_stl10_dcsr_v2_frac1.0"
    "resnet18_cifar10_baseline_frac1.0"
    "resnet18_cifar10_decov_frac1.0"
    "resnet18_cifar10_dcsr_v2_frac1.0"
    "resnet18_stl10_baseline_frac1.0"
    "resnet18_stl10_decov_frac1.0"
    "resnet18_stl10_dcsr_v2_frac1.0"
)

printf "\n"
printf "%-55s  %-10s  %s\n" "EXPERIMENT" "STATUS" "BEST VAL ACC"
printf "%-55s  %-10s  %s\n" "-------------------------------------------------------" "----------" "------------"

for tag in "${EXPERIMENTS[@]}"; do
    TOTAL=$((TOTAL + 1))
    outdir="${BASE_OUTPUT}/${tag}"
    logfile="${outdir}/train.log"

    if [ -f "${outdir}/final_model.pt" ]; then
        status="DONE"
        COMPLETED=$((COMPLETED + 1))
        # Extract best validation accuracy from train.log
        if [ -f "${logfile}" ]; then
            best_acc=$(grep -i "Best Val Acc" "${logfile}" | tail -1 | grep -oE '[0-9]+\.[0-9]+%' || echo "---")
            if [ -z "${best_acc}" ]; then
                best_acc=$(grep -i "Best Val Acc" "${logfile}" | tail -1 | grep -oE '[0-9]+\.[0-9]+' || echo "---")
                if [ "${best_acc}" != "---" ] && [ -n "${best_acc}" ]; then
                    best_acc="${best_acc}%"
                fi
            fi
        else
            best_acc="(no log)"
        fi
    else
        status="PENDING"
        PENDING=$((PENDING + 1))
        best_acc=""
    fi

    printf "%-55s  %-10s  %s\n" "${tag}" "${status}" "${best_acc}"
done

printf "\n"
printf "============================================================\n"
printf "  Total:     %d\n" "${TOTAL}"
printf "  Completed: %d\n" "${COMPLETED}"
printf "  Pending:   %d\n" "${PENDING}"
printf "  Progress:  %d/%d (%.0f%%)\n" "${COMPLETED}" "${TOTAL}" "$(echo "scale=0; ${COMPLETED} * 100 / ${TOTAL}" | bc)"
printf "============================================================\n"
