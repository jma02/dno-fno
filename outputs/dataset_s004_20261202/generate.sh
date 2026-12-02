#!/usr/bin/env bash
# Whole paper dataset from scratch in one pass (no appending, no refilled blocks), JONSWAP/TMA at s ~ U[0.04, 0.06]
# (12-02: below s = 0.04 M3 is nearly exact and carbs_045 loses to it only there). Same composition as
# twoway_x2_dataset_20261124: Stokes 18,432; Benjamin-Feir 18,432; Tanaka and JONSWAP/TMA 29,492 two-way + 3,686 one-way.
# Trajectory families on the batched FP64 kernel (M6, 1024 points, |k| <= 128). Streams balanced on measured rates
# (JONSWAP ~190/min, BF ~120/min, Tanaka ~100/min, Stokes 512 in 9 s):
#   ./generate.sh 1            -> GPU 1: Tanaka, then Stokes
#   ./generate.sh 0 WAIT_PID   -> GPU 0 once WAIT_PID exits: JONSWAP/TMA, then Benjamin-Feir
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
        run benjamin_feir benjamin_feir 2026120205 18432 $(groups benjamin_feir BENJAMIN_FEIR one) ;;
    1)
        run tanaka_two_way tanaka 2026120203 29492 $(groups tanaka TANAKA two)
        run tanaka_one_way tanaka 2026120204 3686 $(groups tanaka TANAKA one)
        run stokes stokes 2026120206 18432 $(groups stokes STOKES one) ;;
esac
