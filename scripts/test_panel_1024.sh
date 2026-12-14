#!/usr/bin/env bash
# Add 896 waves to each 128-wave test panel and score only the new waves.
# bash scripts/test_panel_1024.sh 1 stokes tanaka
# bash scripts/test_panel_1024.sh 0 benjamin_feir jonswap_tma
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CUDA_VISIBLE_DEVICES=${1:?GPU index required}
shift
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_PYTHON_CLIENT_MEM_FRACTION=0.40
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
panel=outputs/test_panel_s004_1024_T200
base=outputs/test_panel_s004_128_T200
extra=$panel/extra
mkdir -p "$extra"
exec >> "$panel/gpu$CUDA_VISIBLE_DEVICES.log" 2>&1
trap 'echo "$(date +%F_%R) failed on line $LINENO"' ERR

if [[ $CUDA_VISIBLE_DEVICES == 0 ]]; then
    echo "$(date +%F_%R) Waiting for FP64 G0 training, validation and timing to release GPU 0"
    while tmux has-session -t '=dno-fb384-g0' 2>/dev/null || \
          [[ -n $(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader) ]]; do
        sleep 30
    done
fi

for family in "$@"; do
    if [[ -f "$panel/${family}_scores.md" ]]; then continue; fi
    if [[ ! -f "$extra/${family}_summary.json" ]]; then
        echo "$(date +%F_%R) Building $family M6 references"
        uv run --no-sync python scripts/build_test_panel.py --family "$family" --n-ics 896 --refill \
            --dataset outputs/dataset_s004_fullband_20261207/arrays --split test --extend "$base" \
            --batch 16 --output "$extra"
    fi
    echo "$(date +%F_%R) Scoring $family"
    uv run --no-sync python scripts/score_test_panel.py --reference "$extra" --family "$family"
    uv run --no-sync python scripts/join_test_panel.py --base "$base" --extra "$extra" --output "$panel" --family "$family"
    echo "$(date +%F_%R) Completed $family"
done
