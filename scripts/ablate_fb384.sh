#!/usr/bin/env bash
# Ten epochs from scratch per arm using the projected FB384 schedule.
# bash scripts/ablate_fb384.sh 0 imp0 mb0 data
# bash scripts/ablate_fb384.sh 1 cp1 ts0 roll0
# bash scripts/ablate_fb384.sh rocm plain
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ${1:?GPU index or rocm required} == rocm ]]; then
    export JAX_PLATFORMS=rocm
    multiplier=()
else
    export JAX_PLATFORMS=cuda CUDA_VISIBLE_DEVICES=$1
    multiplier=(--cs_fused_multiplier)
fi
device=$1
shift
export DATASET=outputs/dataset_s004_fullband_20261207/arrays STOP_AFTER_EPOCH=10
export OUTPUT_ROOT="$PWD/outputs/fb384_projected/ablations_epoch10"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40
export UV_CACHE_DIR="$HOME/.cache/uv" MPLCONFIGDIR="$HOME/.cache/dno-matplotlib"
export TMPDIR="$HOME/.cache/jax-tmp"
mkdir -p "$TMPDIR" "$OUTPUT_ROOT"

for arm in "$@"; do
    case "$arm" in
        plain) flags=(--cs_nested_blocks 0) ;;
        mb0)   flags=(--mode_balanced_weight 0) ;;
        imp0)  flags=(--phase_mechanism_weight 0) ;;
        roll0) flags=(--rollout_training_weight 0) ;;
        ts0)   flags=(--translation_tangent_weight 0) ;;
        cp1)   flags=(--counter_propagating_weight 1) ;;
        data)  flags=(--rollout_training_weight 0 --mode_balanced_weight 0
                      --translation_tangent_weight 0 --phase_mechanism_weight 0) ;;
        *) echo "Unknown ablation $arm" >&2; exit 2 ;;
    esac
    run="$OUTPUT_ROOT/$arm"
    # train_paper.sh auto-resumes an existing run. Only train in a fresh directory.
    mkdir "$run"
    echo "$(date '+%F %R') training $arm on GPU $device"
    RUN_NAME=$arm scripts/train_paper.sh \
        --early_stopping_patience 0 --epochs "$STOP_AFTER_EPOCH" --schedule_epochs "$STOP_AFTER_EPOCH" --batch_size 48 \
        --width 256 --cs_mult_hidden 320 --cs_mult_layers 7 --cs_mult_residual \
        "${multiplier[@]}" --cs_context_hidden 56 --normuon --lr 0.000489 --muon_lr 0.0009863 \
        --gradient_ema_decay 0.08239 --weight_ema_decay 0.993 --weight_ema_start_fraction 0.8869 \
        --data_k_max 384 --label_k_max 384 --counter_propagating_weight 9.589 \
        --phase_mechanism_weight 0.002756 --translation_tangent_weight 1.132 \
        --mode_balanced_weight 12.41 --rollout_training_weight 1.62 "${flags[@]}"

    # The optimized scorer requires CUDA and exactly 28 plain + 4 nested terms.
    if [[ $device == rocm || $arm == plain ]]; then
        echo "$(date '+%F %R') trained $arm. Score separately with eval_jax_panel.py."
        continue
    fi
    for name in tuning test tanaka64 shallow64; do
        case "$name" in
            tuning|test) panel=${name}_panel_s004_32_T200; families=(stokes tanaka benjamin_feir jonswap_tma) ;;
            tanaka64) panel=tanaka_panel_s004_64_T200; families=(tanaka) ;;
            shallow64) panel=shallow_panel_s004_64_T200; families=(jonswap_tma) ;;
        esac
        echo "$(date '+%F %R') scoring $arm on $name"
        uv run --no-sync python scripts/eval_classical_panel.py --orders --hero-nnet 64 \
            --families "${families[@]}" --reference "outputs/$panel" --output "$run/$name" \
            --hero-run "$run" --hero-checkpoint-dir "$run/latest_ckpt" 2>&1 | tee "$run/$name.log"
    done
    echo "$(date '+%F %R') completed $arm"
done
