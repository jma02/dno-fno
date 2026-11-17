#!/usr/bin/env bash
# One-epoch scratch screen of the counter-propagating loss weight with the slope-law retrain's recipe
# (outputs/c27_nested_b16_jonswap_slope_20261114/config.json, seed 0), then the four 32-case T = 200 panels
# that the retrain's per-epoch scorer uses. Usage: launch_counter_propagating_screen.sh <weight>; weight 1 is
# the control. Arms run side by side on GPU 1.
set -euo pipefail
cd /home/johnma/dno-fno

weight=$1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}
export JAX_PLATFORMS=cuda PYTHONUNBUFFERED=1 TMPDIR=/home/johnma/.cache/jax-tmp MPLCONFIGDIR=/home/johnma/.cache/dno-matplotlib
run_name=c27_counterprop_w${weight}_scratch1_$(date +%Y%m%d)
run_dir=outputs/$run_name
mkdir "$run_dir"
printf '%s training %s on GPU %s\n' "$(date +%H:%M)" "$run_name" "$CUDA_VISIBLE_DEVICES"
XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.30 \
    uv run --no-sync python train-jax-10m/1d_dno_fno_jax_ema_grad.py \
    --model cs_dno --cs_n_polys 3 --cs_surface_context_width 8 --cs_nested_blocks 1 --cs_mult_hidden 80 --norm scale \
    --dataset outputs/paper_dataset_jonswap_slope_20261114/arrays --seed 0 --train_fraction 1 --validation_fraction 1 \
    --modes 32 --width 320 --n_blocks 8 --latent 4 --batch_size 16 --epochs 1 --schedule_epochs 1 --stop_after_epoch 1 \
    --rollout_training_weight 1 --rollout_training_start_epoch 1 --rollout_training_ramp_epochs 1 \
    --rollout_training_interval 16 --rollout_training_microbatch 8 --rollout_training_steps 10 \
    --lr 8e-5 --lr_warmup_steps 500 --weight_decay 1e-4 --gradient_ema_decay 0.5 --adam_b1 0.5 --adam_b2 0.99 \
    --weight_ema_decay 0.995 --weight_ema_start_fraction 0.8 --early_stopping_patience 5 \
    --data_k_max 128 --metric_interval 16 \
    --phase_mechanism_weight 0.002574349830754761 --translation_tangent_weight 10 \
    --mode_balanced_weight 6 --mode_balanced_warmup_steps 500 \
    --hadamard_weight 0.04 --hadamard_interval 16 --val_hadamard_interval 16 --hadamard_microbatch 8 \
    --hadamard_warmup_steps 500 --counter_propagating_weight "$weight" --run_name "$run_name" > "$run_dir/console.log" 2>&1
printf '%s scoring %s\n' "$(date +%H:%M)" "$run_name"
XLA_PYTHON_CLIENT_PREALLOCATE=false uv run --no-sync scripts/eval_classical_panel.py --orders \
    --families stokes tanaka benjamin_feir jonswap_tma \
    --reference outputs/jonswap_slope_panel_20261114/reference_four_T200 --output "$run_dir/panel_T200" \
    --hero-nnet 64 --hero-run "$run_dir" --hero-checkpoint-dir "$run_dir/latest_ckpt" > "$run_dir/panel_T200.log" 2>&1
printf '%s finished %s\n' "$(date +%H:%M)" "$run_name"
