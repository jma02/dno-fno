#!/usr/bin/env bash
# Tanaka two-way top-up with the batched FP64 kernel, on GPU 1 alongside the JONSWAP generation (generate.sh's own
# Tanaka stage was dropped by stopping its parent shell; the JONSWAP process continues).
set -eu
cd /home/johnma/dno-fno
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR=/home/johnma/.cache/jax-tmp
T=outputs/twoway_dataset_20261120
echo "$(date '+%m-%d %H:%M') tanaka start"
uv run --no-sync scripts/generate_paper_dataset.py --family tanaka --groups main_m2_q1 main_m3_q1 main_m3_q2 \
    --num-simulations 9719 --seed 2026112001 --output-root $T/generated/tanaka --batch-size 128 --gpu
echo "$(date '+%m-%d %H:%M') done"
