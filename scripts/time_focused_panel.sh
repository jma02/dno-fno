#!/usr/bin/env bash
# GPU=GPU-<uuid> bash scripts/time_focused_panel.sh
# First retained case per depth in the T=200 archive: index 1 is finite, 0 deep.
# The crest benchmarks use the median number of steps to the highest valid M6 crest in each group.
set -euo pipefail
root=$(dirname "$(dirname "$(realpath "$0")")")
out="$root/outputs/focused_horizon_32/ada_timings"
mkdir -p "$out"
tag=s004_c45_had0_normuon_fb_d384_e10_f32
hero=fourier_fused_features_product_overlap_exactg0_nestedfused_contextbatch_projectiontranspose_fieldstride_gelureuse_branchmajor_contextreal_cudacontext_cudahead_cudatail_cudaexactg1_cudafields_spectral_all_boundaries_stages_carry_local
export CUDA_VISIBLE_DEVICES="${GPU:?Set GPU to the idle GPU UUID}" JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_FLAGS=--xla_gpu_experimental_stream_annotation=true
for entry in 'finite_terminal 1 5360' 'deep_terminal 0 5360' 'finite_crest 1 7680' 'deep_crest 0 8000'; do
    read -r panel index steps <<< "$entry"
    if [[ -f "$out/$panel.json" ]]; then continue; fi
    echo "$(date +%H:%M) $panel: $steps steps"
    uv run --no-sync python "$root/scripts/time_single_rollouts.py" --families focused \
        --trajectories "$root/outputs/focused_test_panel_32_T200" --case-index "$index" --steps "$steps" \
        --methods "$hero" M{1..6}_boundaries_stages_carry_local --classical-backend optimized \
        --reference cached_M6 --repeats 3 --require-idle-gpu --graph-fft --unroll-stages --bernoulli-fft cufftdx_both \
        --materialize-spectra --pack-saved-inputs --ept 8 --pad-factor 1 --hero-nnet 64 \
        --candidate-run "$root/outputs/c27_nested_b16_$tag" --checkpoint best_weight_ema \
        --checkpoint-dir "$root/outputs/jonswap_slope_panel_20261114/${tag}_ckpts/epoch10" \
        --output "$out/$panel.json" >> "$out/$panel.log" 2>&1
done
