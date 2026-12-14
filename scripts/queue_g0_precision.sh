#!/usr/bin/env bash
# Reserve neither CARBS worker. Wait for its final screen, not a gap between subprocesses.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
search=outputs/carbs_fb384
echo "$(date '+%F %R') Waiting for trial_000 validation and the first idle GPU released by the 12-screen search"
while true; do
    if [[ -s $search/trial_000/shallow64/jonswap_tma.json ]]; then
        for gpu in 0 1; do
            if tmux has-session -t '=dno-carbs-fb384' 2>/dev/null; then
                awk -v gpu="$gpu" '
                    $3 == "GPU" && $5 == "start" {started++}
                    $3 == "GPU" && $4 == gpu {done = ($6 == "geomeans/M3")}
                    END {exit !(started == 12 && done)}
                ' "$search/driver.log" || continue
            fi
            if tmux has-session -t "=dno-panel128-$gpu" 2>/dev/null; then continue; fi
            pids=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader) || continue
            [[ -z $pids ]] || continue
            echo "$(date '+%F %R') GPU $gpu free; starting one fresh FP64 G0 epoch"
            export CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_PREALLOCATE=false
            export JAX_PLATFORMS=cuda PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
            export TMPDIR="$HOME/.cache/jax-tmp" UV_CACHE_DIR="$HOME/.cache/uv" MPLCONFIGDIR="$HOME/.cache/dno-matplotlib"
            exec uv run --no-sync python -u scripts/ablate_g0_precision.py
        done
    fi
    sleep 30
done
