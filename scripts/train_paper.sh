#!/usr/bin/env bash
# Paper CS-DNO recipe. Existing checkpoints resume; use a new RUN_NAME to start from scratch.
# Extra trainer flags are appended after the recipe and override it (e.g. --early_stopping_patience 0).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

dataset=${DATASET:-outputs/paper_dataset/arrays}
run_name=${RUN_NAME:-paper_csdno}
output_root=${OUTPUT_ROOT:-outputs}
stop_after_epoch=${STOP_AFTER_EPOCH:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export JAX_PLATFORMS=cuda,cpu PYTHONUNBUFFERED=1  # cpu: jax.debug.print (the SOAP eigh warning) needs a host device
export UV_CACHE_DIR=${UV_CACHE_DIR:-/tmp/dno-uv-cache} MPLCONFIGDIR=${MPLCONFIGDIR:-/tmp/dno-matplotlib}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.40}
mkdir -p "$output_root/$run_name"
exec >> "$output_root/$run_name/launch.log" 2>&1
printf '%s training %s through epoch %s on GPU %s\n' "$(date +%H:%M)" "$run_name" "$stop_after_epoch" "$CUDA_VISIBLE_DEVICES"
uv run --no-sync python train-jax-10m/1d_dno_fno_jax_ema_grad.py \
  --model cs_dno --norm scale \
  --dataset "$dataset" \
  --width 320 --n_blocks 8 --latent 4 --cs_mult_hidden 80 --cs_n_polys 3 \
  --cs_surface_context_width 8 --cs_nested_blocks 1 \
  --batch_size 16 --epochs 60 --stop_after_epoch "$stop_after_epoch" --seed 0 \
  --train_fraction 1 --validation_fraction 1 --early_stopping_patience 5 \
  --lr 8e-5 --lr_warmup_steps 500 --schedule_epochs 1 --lr_continuation 8e-6 \
  --gradient_ema_decay 0.5 --adam_b1 0.5 --adam_b2 0.99 \
  --weight_ema_decay 0.995 --weight_ema_start_fraction 0.8 \
  --data_k_max 128 \
  --mode_balanced_weight 6 --mode_balanced_warmup_steps 500 \
  --translation_tangent_weight 10 \
  --phase_mechanism_weight 0.002574349830754761 \
  --hadamard_weight 0.04 --hadamard_warmup_steps 500 --hadamard_interval 16 \
  --val_hadamard_interval 16 --hadamard_microbatch 8 --metric_interval 16 \
  --rollout_training_weight 1 \
  --rollout_training_start_epoch 1 --rollout_training_ramp_epochs 1 \
  --rollout_training_interval 16 --rollout_training_microbatch 8 --rollout_training_steps 10 \
  --output_root "$output_root" --run_name "$run_name" "$@"
printf '%s stopped after epoch %s\n' "$(date +%H:%M)" "$stop_after_epoch"
