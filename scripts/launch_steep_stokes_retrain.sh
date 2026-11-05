#!/usr/bin/env bash
# Hero recipe (c27_nested_b16 nested CS-DNO, B16, LR 8e-5 one-epoch schedule then 8e-6 continuation) from scratch on
# the steep-Stokes dataset. STOP_AFTER_EPOCH (default 1) bounds this launch; rerunning with a larger value resumes.
set -euo pipefail
cd /home/johnma/dno-fno

run_name=c27_nested_b16_steep_stokes_20261105
stop_after_epoch=${STOP_AFTER_EPOCH:-1}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export JAX_PLATFORMS=cuda PYTHONUNBUFFERED=1
export UV_CACHE_DIR=/tmp/dno-uv-cache MPLCONFIGDIR=/tmp/dno-matplotlib
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.40
mkdir -p outputs/$run_name
exec >> outputs/$run_name/launch.log 2>&1
printf '%s training %s through epoch %s on GPU %s\n' "$(date +%H:%M)" "$run_name" "$stop_after_epoch" "$CUDA_VISIBLE_DEVICES"
uv run --no-sync python train-jax-10m/1d_dno_fno_jax_ema_grad.py \
  --model cs_dno --norm scale \
  --dataset outputs/paper_dataset_stokes_steep_20261104/arrays \
  --width 320 --n_blocks 8 --latent 4 --cs_mult_hidden 80 --cs_n_polys 3 \
  --cs_normalize_surface_features --cs_surface_context_width 8 \
  --cs_nested_blocks 1 --cs_baseline_order 1 --cs_baseline_true_depth \
  --batch_size 16 --epochs 60 --stop_after_epoch "$stop_after_epoch" --seed 0 \
  --train_fraction 1 --validation_fraction 1 --early_stopping_patience 5 \
  --lr 8e-5 --lr_warmup_steps 500 --schedule_epochs 1 --lr_continuation 8e-6 \
  --gradient_ema_decay 0.5 --adam_b1 0.5 --adam_b2 0.99 \
  --weight_ema_decay 0.995 --weight_ema_start_fraction 0.8 \
  --data_normalization target --data_k_max 128 \
  --mode_balanced_weight 6 --mode_balanced_warmup_steps 500 \
  --translation_tangent_weight 10 --translation_tangent_scope tanaka \
  --phase_mechanism all_momentum --phase_mechanism_weight 0.002574349830754761 \
  --hadamard_weight 0.04 --hadamard_warmup_steps 500 --hadamard_interval 16 \
  --val_hadamard_interval 16 --hadamard_microbatch 8 --metric_interval 16 \
  --rollout_training_weight 1 --rollout_training_loss full \
  --rollout_training_start_epoch 1 --rollout_training_ramp_epochs 1 \
  --rollout_training_interval 16 --rollout_training_microbatch 8 --rollout_training_steps 10 \
  --run_name "$run_name"
printf '%s stopped after epoch %s\n' "$(date +%H:%M)" "$stop_after_epoch"
