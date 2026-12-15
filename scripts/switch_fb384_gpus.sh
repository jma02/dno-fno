#!/usr/bin/env bash
# Migrate the running projected FB384 job at a saved epoch, then finish its original evaluation queue.
# bash scripts/switch_fb384_gpus.sh %<training-pane>
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=1 JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40
export TMPDIR="$HOME/.cache/jax-tmp" UV_CACHE_DIR="$HOME/.cache/uv" MPLCONFIGDIR="$HOME/.cache/dno-matplotlib"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export DATASET=outputs/dataset_s004_fullband_20261207/arrays OUTPUT_ROOT="$PWD/outputs/fb384_projected" RUN_NAME=epoch10 STOP_AFTER_EPOCH=10
run="$OUTPUT_ROOT/$RUN_NAME"
exec >> "$run/queue.log" 2>&1
trap 'echo "$(date "+%F %R") Handoff failed on line $LINENO"' ERR

pane=${1:?original training pane required}
panel=outputs/test_panel_s004_1024_T200
latest="$run/latest_ckpt/metadata.json"
first_config=$(stat -c %Y "$run/config.json")
echo "$(date "+%F %R") Waiting for the epoch 1 checkpoint and JONSWAP/TMA panel"
while [[ ! -f $latest || ! -f "$run/best_val_ckpt/metadata.json" ]]; do
    tmux list-panes -t "$pane" >/dev/null
    sleep 2
done
single_seconds=$(( $(stat -c %Y "$latest") - first_config ))

# Keep the original job running if the panel is delayed. Only interrupt this
# pane after its checkpoint writes finish and the next epoch has started.
while true; do
    [[ $(tmux display-message -p -t "$pane" '#{session_name}') == dno-fb384-projected-e10 ]] || exit 1
    epoch=$(uv run --no-sync python -c 'import json,sys; print(json.load(open(sys.argv[1]))["epoch"])' "$latest")
    if (( epoch >= 9 )); then exit 0; fi
    trial=$((epoch + 1))
    marker=$(printf 'Train %03d:' "$trial")
    if [[ -f "$panel/jonswap_tma_scores.md" && $(tail -c 4096 "$run/launch.log") == *"$marker"* ]] &&
       (( $(date +%s) - $(stat -c %Y "$latest") < 600 )); then
        jobs=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
        if [[ -z "$jobs" ]]; then break; fi
    fi
    sleep 5
done
echo "$(date "+%F %R") Switching at the epoch $epoch checkpoint. GPU 1 epoch 1 took ${single_seconds}s including validation"
tmux send-keys -t "$pane" C-c
while tmux has-session -t '=dno-fb384-projected-e10' 2>/dev/null; do sleep 1; done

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

if [[ $devices == 1 ]]; then
    # Reuse the padded M6 references. Keep the paper EMA scores separate from the old sweep.
    (
        export CUDA_VISIBLE_DEVICES=0
        paper=outputs/c27_nested_b16_s004_c45_had0_normuon_fb_d384_e10_f32
        for sweep in outputs/jonswap_steepness_sweep_20261112{,_b,_c}; do
            echo "$(date "+%F %R") Rescoring $sweep on GPU 0"
            uv run --no-sync python -u scripts/eval_classical_panel.py --orders --hero-nnet 64 \
                --families jonswap_tma --reference "$sweep" --output "$sweep/fb384_e10" \
                --hero-run "$paper" --hero-checkpoint-dir "$paper/latest_ckpt"
        done
        echo "$(date "+%F %R") Finished steepness sweep"
    ) &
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
