#!/usr/bin/env bash
# Run one queue per Ada. The control is s004_c45_had0_normuon_fb_d384_e10_f32.
# bash scripts/ablate_e10.sh 0 mb0 imp0 data
# bash scripts/ablate_e10.sh 1 roll0 ts0 cp1
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${1:?GPU index required}
shift
export DATASET=outputs/dataset_s004_fullband_20261207/arrays STOP_AFTER_EPOCH=10
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export TMPDIR="$HOME/.cache/jax-tmp"
mkdir -p "$TMPDIR"

for arm in "$@"; do
    case "$arm" in
        mb0)   flags=(--mode_balanced_weight 0) ;;
        imp0)  flags=(--phase_mechanism_weight 0) ;;
        roll0) flags=(--rollout_training_weight 0) ;;
        ts0)   flags=(--translation_tangent_weight 0) ;;
        cp1)   flags=(--counter_propagating_weight 1) ;;
        data)  flags=(--rollout_training_weight 0 --mode_balanced_weight 0
                      --translation_tangent_weight 0 --phase_mechanism_weight 0) ;;
        *) echo "Unknown ablation $arm" >&2; exit 2 ;;
    esac
    tag=s004_c45_had0_normuon_fb_d384_${arm}_e10_f32
    run=outputs/c27_nested_b16_$tag
    # train_paper.sh auto-resumes an existing run. Only train in a fresh directory.
    mkdir "$run"
    echo "$(date '+%F %R') training $tag on GPU $CUDA_VISIBLE_DEVICES"
    RUN_NAME=${run#outputs/} scripts/train_paper.sh \
        --early_stopping_patience 0 --schedule_epochs 10 --batch_size 48 \
        --width 256 --cs_mult_hidden 320 --cs_mult_layers 7 --cs_mult_residual \
        --cs_fused_multiplier --cs_context_hidden 56 --normuon --lr 0.000489 --muon_lr 0.0009863 \
        --gradient_ema_decay 0.08239 --weight_ema_decay 0.993 --weight_ema_start_fraction 0.8869 \
        --data_k_max 384 --label_k_max 384 --counter_propagating_weight 9.589 \
        --phase_mechanism_weight 0.002756 --translation_tangent_weight 1.132 \
        --mode_balanced_weight 12.41 --hadamard_weight 0 --rollout_training_weight 1.62 "${flags[@]}"

    for panel in tuning_panel_s004_32_T200 test_panel_s004_32_T200 shallow_panel_s004_64_T200 tanaka_panel_s004_64_T200; do
        families=(stokes tanaka benjamin_feir jonswap_tma)
        dest=outputs/$panel/$tag
        case "$panel" in
            tuning*) dest+=_epoch10 ;;
            shallow*) families=(jonswap_tma) ;;
            tanaka*) families=(tanaka) ;;
        esac
        echo "$(date '+%F %R') scoring $dest"
        uv run --no-sync python scripts/eval_classical_panel.py --orders --hero-nnet 64 \
            --families "${families[@]}" --reference "outputs/$panel" --output "$dest" \
            --hero-run "$run" --hero-checkpoint-dir "$run/latest_ckpt" 2>&1 | tee "$dest.log"
    done
    echo "$(date '+%F %R') completed $tag"
done
