#!/usr/bin/env bash
# Batch-one full-horizon timing on one idle GPU: per family, (1) the optimized epoch-37 hero and M1-M6 with the
# persistent classical kernel in one process, then (2) M1-M6 with the published interleaved cuFFTDx classical path.
# Usage: GPU=GPU-<uuid> scripts/launch_classical_persistent_timing.sh outputs/classical_persistent_20261102/timing
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:?output directory}
mkdir -p "$out"
hero=fourier_fused_features_product_overlap_exactg0_nestedfused_contextbatch_projectiontranspose_fieldstride_gelureuse_branchmajor_contextreal_cudacontext_cudahead_cudatail_cudaexactg1_cudafields_spectral_all_boundaries_stages_carry_local
classical=(M1_boundaries_stages_carry_local M2_boundaries_stages_carry_local M3_boundaries_stages_carry_local
           M4_boundaries_stages_carry_local M5_boundaries_stages_carry_local M6_boundaries_stages_carry_local)
common=(--reference cached_M6 --repeats 3 --require-idle-gpu --graph-fft --unroll-stages --bernoulli-fft cufftdx_both
        --materialize-spectra --pack-saved-inputs --ept 8 --pad-factor 1)
for family in stokes jonswap_tma tanaka benjamin_feir; do
  CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_FLAGS=--xla_gpu_experimental_stream_annotation=true \
    uv run --no-sync python scripts/time_single_rollouts.py --families "$family" --methods "$hero" "${classical[@]}" \
    "${common[@]}" --classical-backend persistent --candidate-run outputs/c27_nested_b16_ema_low_lr_ep60_20261014 \
    --checkpoint best_weight_ema --checkpoint-dir outputs/c27_nested_b16_ema_low_lr_ep60_20261014/rollout_best_epoch37_ckpt \
    --output "$out/persistent_$family.json"
  CUDA_VISIBLE_DEVICES=$GPU XLA_PYTHON_CLIENT_PREALLOCATE=false \
    uv run --no-sync python scripts/time_single_rollouts.py --families "$family" --methods "${classical[@]}" \
    "${common[@]}" --classical-backend interleaved_cufftdx --output "$out/interleaved_$family.json"
done
echo "$(date +%H:%M) timing complete"
