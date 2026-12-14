#!/usr/bin/env bash
# Run once per GPU: bash scripts/test_panel_128.sh 0 stokes tanaka
#                   bash scripts/test_panel_128.sh 1 jonswap_tma benjamin_feir
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${1:?GPU index required}
shift
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
panel=outputs/test_panel_s004_128_T200
old=outputs/test_panel_s004_32_T200
mkdir -p "$panel"
exec >> "$panel/gpu$CUDA_VISIBLE_DEVICES.log" 2>&1
trap 'echo "$(date +%F_%R) failed on line $LINENO"' ERR

for family in "$@"; do
    exclude=("$old/${family}_trajs.npz")
    selection=stratified
    case "$family" in
        stokes) exclude+=(outputs/jonswap_slope_panel_20261114/reference_four_T200/stokes_trajs.npz) ;;
        benjamin_feir) exclude+=("$old/bf_profile_3711768.npz") ;;
        jonswap_tma) selection=uniform ;;
    esac
    if [[ ! -f "$panel/${family}_summary.json" ]]; then
        echo "$(date +%F_%R) Building $family M6 references"
        uv run --no-sync python scripts/build_test_panel.py --family "$family" --n-ics 128 --refill \
            --dataset outputs/dataset_s004_fullband_20261207/arrays --split test --selection "$selection" \
            --exclude "${exclude[@]}" --batch 16 --output "$panel"
    fi
done
echo "$(date +%F_%R) Completed references for $*"
for family in "$@"; do
    echo "$(date +%F_%R) Scoring $family"
    uv run --no-sync python scripts/score_test_panel.py --reference "$panel" --family "$family"
done
echo "$(date +%F_%R) Completed evaluation for $*"
