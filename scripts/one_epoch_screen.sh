#!/usr/bin/env bash
# One-epoch screen of the paper recipe on one GPU: trains from scratch for one epoch (warmup + cosine span the epoch)
# with extra trainer flags, then scripts/score_epochs.sh scores it on the 32-case-per-family tuning panel (T = 200, x M3).
# Usage: scripts/one_epoch_screen.sh DATASET TAG GPU [TRAINER FLAGS ...]
# Run: outputs/c27_nested_b16_TAG; scores append to outputs/tuning_panel_s004_32_T200/one_epoch_scores.log
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/.."
dataset=$1 tag=$2 gpu=$3
shift 3
run=c27_nested_b16_$tag
CUDA_VISIBLE_DEVICES=$gpu DATASET=$dataset RUN_NAME=$run STOP_AFTER_EPOCH=1 scripts/train_paper.sh \
    --early_stopping_patience 0 "$@" &
scripts/score_epochs.sh outputs/$run $tag $! $gpu 1 >> outputs/tuning_panel_s004_32_T200/one_epoch_scores.log 2>&1
