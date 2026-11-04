#!/usr/bin/env bash
set -euo pipefail
cd /home/johnma/dno-fno

run_name=c27_nested_b16_ema_low_lr_ep60_20261014
run_dir=outputs/$run_name
reference_dir=outputs/hero_persistent_20261103/reference_T200
stop_after_epoch=${STOP_AFTER_EPOCH:-42}
export CUDA_VISIBLE_DEVICES
CUDA_VISIBLE_DEVICES=$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)
gpu_processes=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid --format=csv,noheader)
[[ -z "$gpu_processes" ]] || { printf 'GPU 0 is occupied; continuation not started\n' >&2; exit 1; }
exec >> "$run_dir/continuation_20261103.log" 2>&1
export JAX_PLATFORMS=cuda PYTHONUNBUFFERED=1
export UV_CACHE_DIR=/tmp/dno-uv-cache MPLCONFIGDIR=/tmp/dno-matplotlib
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.40

read -r completed best_epoch < <(uv run --no-sync python -c \
  'import json, sys; m=json.load(open(sys.argv[1])); print(m["epoch"], m["best_epoch"])' \
  "$run_dir/latest_ckpt/metadata.json")
printf '%s resuming after epoch %s; best EMA-validation epoch %s\n' "$(date +%H:%M)" "$completed" "$best_epoch"
for ((epoch=completed+1; epoch<=stop_after_epoch; epoch++)); do
  if (( completed - best_epoch >= 5 )); then
    printf '%s early stopping: five epochs without EMA-validation improvement\n' "$(date +%H:%M)"
    break
  fi
  printf '%s continuing candidate through epoch %s at LR 8e-6\n' "$(date +%H:%M)" "$epoch"
  uv run --no-sync python train-jax-10m/1d_dno_fno_jax_ema_grad.py \
    --model cs_dno --norm scale \
    --dataset outputs/paper_dataset_full_equal_tanaka_hard128_20260918/arrays \
    --width 320 --n_blocks 8 --latent 4 --cs_mult_hidden 80 --cs_n_polys 3 \
    --cs_normalize_surface_features --cs_surface_context_width 8 \
    --cs_nested_blocks 1 --cs_baseline_order 1 --cs_baseline_true_depth \
    --batch_size 16 --epochs 60 --stop_after_epoch "$epoch" --seed 0 \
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
  read -r completed best_epoch < <(uv run --no-sync python -c \
    'import json, sys; m=json.load(open(sys.argv[1])); print(m["epoch"], m["best_epoch"])' \
    "$run_dir/latest_ckpt/metadata.json")
  (( completed == epoch )) || break
  printf '%s evaluating epoch %s weight EMA on all 128 T=200 rollouts\n' "$(date +%H:%M)" "$epoch"
  eval_dir=$run_dir/eval_epoch${epoch}_weight_ema_persistent_T200
  for family in stokes tanaka benjamin_feir jonswap_tma; do
    family_reference=$reference_dir
    if [[ "$family" == tanaka || "$family" == benjamin_feir ]]; then
      family_reference=outputs/hero_speed_20261019/contextreal_eval
    fi
    XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_experimental_stream_annotation=true \
      uv run --no-sync python scripts/eval_classical_panel.py \
        --hero-run "$run_dir" --hero-checkpoint-dir "$run_dir/latest_ckpt" \
        --hero-nnet 64 --orders --families "$family" \
        --reference "$family_reference" --output "$eval_dir"
  done
  uv run --no-sync python - "$run_dir" "$epoch" <<'PY'
import json
from pathlib import Path
import shutil
import sys
import numpy as np

run, epoch = Path(sys.argv[1]), int(sys.argv[2])
candidate = run / f"eval_epoch{epoch}_weight_ema_persistent_T200"
best = run / "rollout_best_persistent_T200_ckpt"
baseline = Path("outputs/hero_persistent_20261103/accuracy_T200")
if best.exists():
    selected_epoch = json.loads((best / "metadata.json").read_text())["epoch"]
    baseline = run / f"eval_epoch{selected_epoch}_weight_ema_persistent_T200"
ratios = []
for family in ("stokes", "tanaka", "benjamin_feir", "jonswap_tma"):
    current = json.loads((candidate / f"{family}.json").read_text())["orders"]["hero"]
    prior = json.loads((baseline / f"{family}.json").read_text())["orders"]["hero"]
    if current["finite"] != 32:
        raise FloatingPointError(f"{family}: incomplete finite rollout cohort")
    ratio = np.asarray(current["terminal_eta_errors"]) / np.asarray(prior["terminal_eta_errors"])
    ratios.extend(ratio)
    print(f"{family}: median terminal surface error {100 * current['median_finite']:.8g}%; "
          f"paired geometric ratio {np.exp(np.log(ratio).mean()):.6f}", flush=True)
score = float(np.exp(np.log(ratios).mean()))
print(f"Epoch {epoch}: pooled paired terminal ratio {score:.6f} versus {baseline}", flush=True)
if score < 1:
    if best.exists():
        shutil.rmtree(best)
    shutil.copytree(run / "latest_ckpt", best)
    print(f"Saved epoch {epoch} as best persistent T=200 checkpoint", flush=True)
PY
done
printf '%s continuation complete at epoch %s; best EMA-validation epoch %s\n' "$(date +%H:%M)" "$completed" "$best_epoch"
