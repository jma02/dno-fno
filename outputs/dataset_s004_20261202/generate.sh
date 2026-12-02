#!/usr/bin/env bash
# Tanaka and JONSWAP/TMA regenerated from scratch, one run per family at a stated law (no appended blocks):
# two-way : one-way = 8 : 1 (29,492 : 3,686, the x2 dataset's overall split), groups even within each part, and
# JONSWAP/TMA slope s ~ U[0.04, 0.06] (12-02: below s = 0.04 M3 is nearly exact and carbs_045 loses to it only there).
# Stokes and Benjamin-Feir stay as in twoway_x2_dataset_20261124. Batched FP64 kernel (M6, 1024 points, |k| <= 128).
# Streams balanced on measured rates (JONSWAP ~190/min, Tanaka ~110/min):
#   ./generate.sh 1            -> GPU 1: Tanaka two-way
#   ./generate.sh 0 WAIT_PID   -> GPU 0 once WAIT_PID exits: JONSWAP/TMA two-way and one-way, then Tanaka one-way
set -eu
cd /home/johnma/dno-fno
gpu=$1 wait_pid=${2-}
while [ -n "$wait_pid" ] && kill -0 "$wait_pid" 2>/dev/null; do sleep 15; done
export CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR=/home/johnma/.cache/jax-tmp
D=outputs/dataset_s004_20261202
groups() {  # module PREFIX two|one
    uv run --no-sync python -c "
import re, sys
from solver.gen_data.${1}_sampling import ${2}_PARAMETER_GROUPS as G
two = lambda g: g.endswith('__right_0p5') or bool((m := re.fullmatch(r'main_m(\d)_q(\d)', g)) and 0 < int(m[2]) < int(m[1]))
print(' '.join(g for g in G if two(g) == (sys.argv[1] == 'two')))" $3 2>/dev/null
}
run() {  # name family seed count groups...
    echo "$(date '+%m-%d %H:%M') GPU $gpu $1 start"
    uv run --no-sync scripts/generate_paper_dataset.py --family $2 --seed $3 --num-simulations $4 --groups ${@:5} \
        --output-root $D/generated/$1 --batch-size 128 --solver-batch-size 128 --gpu
    echo "$(date '+%m-%d %H:%M') GPU $gpu $1 done"
}
case $gpu in
    0)
        run jonswap_two_way jonswap_tma 2026120201 29492 $(groups jonswap_tma JONSWAP_TMA two)
        run jonswap_one_way jonswap_tma 2026120202 3686 $(groups jonswap_tma JONSWAP_TMA one)
        run tanaka_one_way tanaka 2026120204 3686 $(groups tanaka TANAKA one) ;;
    1)
        run tanaka_two_way tanaka 2026120203 29492 $(groups tanaka TANAKA two) ;;
esac
