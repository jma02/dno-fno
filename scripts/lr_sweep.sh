#!/usr/bin/env bash
# One-epoch peak-lr sweep of the paper recipe on one GPU: each lr trains from scratch for one epoch (warmup + cosine
# span the epoch), then scripts/score_epochs.sh scores it on the four 32-case panels (T = 200, x M3).
# Usage: scripts/lr_sweep.sh DATASET TAG GPU LR [LR ...]; scores append to outputs/jonswap_slope_panel_20261114/TAG_scores.log
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dataset=$1 tag=$2 gpu=$3
shift 3
for lr in "$@"; do
    run=c27_nested_b16_${tag}_lr${lr}
    CUDA_VISIBLE_DEVICES=$gpu DATASET=$dataset RUN_NAME=$run STOP_AFTER_EPOCH=1 scripts/train_paper.sh \
        --early_stopping_patience 0 --lr "$lr" &
    scripts/score_epochs.sh outputs/$run ${tag}_lr$lr $! $gpu 1 >> outputs/jonswap_slope_panel_20261114/${tag}_scores.log 2>&1
done
