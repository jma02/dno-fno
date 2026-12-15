#!/usr/bin/env bash
# Migrate the running projected FB384 job at a saved epoch, then finish its original evaluation queue.
# bash scripts/switch_fb384_gpus.sh <trainer-pid> <one-GPU epoch seconds>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40
export TMPDIR="$HOME/.cache/jax-tmp" UV_CACHE_DIR="$HOME/.cache/uv" MPLCONFIGDIR="$HOME/.cache/dno-matplotlib"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export DATASET=outputs/dataset_s004_fullband_20261207/arrays OUTPUT_ROOT="$PWD/outputs/fb384_projected" RUN_NAME=epoch10 STOP_AFTER_EPOCH=10
run="$OUTPUT_ROOT/$RUN_NAME"
exec >> "$run/queue.log" 2>&1
trap 'echo "$(date "+%F %R") Handoff failed on line $LINENO"' ERR

trainer=${1:?original Python trainer PID required}
single_seconds=${2:?measured one-GPU epoch duration required}
session=dno-fb384-projected-e10
panel=outputs/test_panel_s004_1024_T200
latest="$run/latest_ckpt/metadata.json"
echo "$(date "+%F %R") Waiting for the next checkpoint from trainer $trainer and a free GPU 0"

# Wait for the next progress bar so that any best-checkpoint write is also complete.
while true; do
    [[ /proc/$trainer/fd/1 -ef "$run/launch.log" ]] || { echo "Original trainer exited"; exit 1; }
    epoch=$(jq -r .epoch "$latest")
    if (( epoch >= 9 )); then exit 0; fi
    trial=$((epoch + 1))
    marker=$(printf 'Train %03d:' "$trial")
    if (( $(date +%s) - $(stat -c %Y "$latest") < 60 )) &&
       [[ -f "$panel/jonswap_tma_scores.md" && $(tail -c 4096 "$run/launch.log") == *"$marker"* ]]; then
        jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
        if [[ -z "$jobs" ]]; then break; fi
    fi
    sleep 2
done
# SIGINT can be swallowed by JAX's garbage-collection callback. Signal only
# the trainer attached to this run, then let its set -e wrapper exit.
leader=$(tmux list-panes -t "$session" -F '#{pane_pid}')
if [[ $(ps -o sid= -p "$trainer" | tr -d ' ') != "$leader" || ! /proc/$trainer/fd/1 -ef "$run/launch.log" ]]; then
    echo "Trainer no longer matches the original session and log. Aborting handoff."
    exit 1
fi
echo "$(date "+%F %R") Switching at the epoch $epoch checkpoint. GPU 1 baseline ${single_seconds}s including validation"
kill -TERM "$trainer"
deadline=$((SECONDS + 60))
while kill -0 "$trainer" 2>/dev/null || tmux has-session -t "=$session" 2>/dev/null; do
    if (( SECONDS >= deadline )); then
        echo "Original job still present after 60 seconds. No second trainer started."
        exit 1
    fi
    sleep 1
done

train_projected() {
    CUDA_VISIBLE_DEVICES="$1" STOP_AFTER_EPOCH="$2" scripts/train_paper.sh --epochs 10 --schedule_epochs 10 --early_stopping_patience 0 --batch_size 48 \
      --width 256 --cs_mult_hidden 320 --cs_mult_layers 7 --cs_mult_residual --cs_fused_multiplier --cs_context_hidden 56 \
      --normuon --lr 0.000489 --muon_lr 0.0009863 --gradient_ema_decay 0.08239 --weight_ema_decay 0.993 \
      --weight_ema_start_fraction 0.8869 --data_k_max 384 --label_k_max 384 --counter_propagating_weight 9.589 \
      --phase_mechanism_weight 0.002756 --translation_tangent_weight 1.132 --mode_balanced_weight 12.41 --rollout_training_weight 1.62
}

devices=1
if train_projected 0,1 "$trial"; then
    dual_seconds=$(( $(stat -c %Y "$latest") - $(stat -c %Y "$run/config.json") ))
    echo "$(date "+%F %R") GPUs 0,1 epoch $trial took ${dual_seconds}s including validation"
    if (( dual_seconds < single_seconds )); then devices=0,1; fi
else
    echo "$(date "+%F %R") Two-GPU trial failed. Returning to GPU 1 from the last completed epoch"
fi

echo "$(date "+%F %R") Continuing through epoch 10 on GPU(s) $devices"
train_projected "$devices" 10
for name in tuning tanaka64 shallow64; do
  case "$name" in
    tuning) panel=tuning_panel_s004_32_T200; families=(stokes tanaka benjamin_feir jonswap_tma) ;;
    tanaka64) panel=tanaka_panel_s004_64_T200; families=(tanaka) ;;
    shallow64) panel=shallow_panel_s004_64_T200; families=(jonswap_tma) ;;
  esac
  echo "$(date "+%F %R") Scoring $name"
  uv run --no-sync python -u scripts/eval_classical_panel.py --orders --hero-nnet 64 --families "${families[@]}" \
    --reference "outputs/$panel" --output "$run/$name" --hero-run "$run" --hero-checkpoint-dir "$run/latest_ckpt"
done
echo "$(date "+%F %R") Finished GPU rollouts, scoring frozen spectrum sensitivity on CPU"
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" nice -n 10 uv run --no-sync python -u scripts/check_fb384_spectrum.py "$run" > "$run/spectrum.log" 2>&1
echo "$(date "+%F %R") Finished"
