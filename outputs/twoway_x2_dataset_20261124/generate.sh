#!/usr/bin/env bash
# Extra two-way simulations for JONSWAP/TMA and Tanaka at the kernel-dataset law (batched FP64 kernel, M6, 1024 points,
# |k| <= 128), new seeds: +14,746 per family, doubling each family's two-way count (kernel_dataset_20261121 has 14,746).
# Two streams balanced on the measured rates (JONSWAP ~2x Tanaka per simulation):
#   ./generate.sh 0 WAIT_PID  -> GPU 0: JONSWAP two-way 14,746, then Tanaka two-way 3,629
#   ./generate.sh 1 WAIT_PID  -> GPU 1: Tanaka two-way 11,117
set -eu
cd /home/johnma/dno-fno
gpu=$1 wait_pid=$2
while kill -0 "$wait_pid" 2>/dev/null; do sleep 15; done
export CUDA_VISIBLE_DEVICES=$gpu XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR=/home/johnma/.cache/jax-tmp
D=outputs/twoway_x2_dataset_20261124
groups() {
    uv run --no-sync python -c "
import re
from solver.gen_data.${1}_sampling import ${2}_PARAMETER_GROUPS as G
two = lambda g: g.endswith('__right_0p5') or bool((m := re.fullmatch(r'main_m(\d)_q(\d)', g)) and 0 < int(m[2]) < int(m[1]))
print(' '.join(g for g in G if two(g)))" 2>/dev/null
}
run() {  # name family seed count groups...
    echo "$(date '+%m-%d %H:%M') GPU $gpu $1 start"
    uv run --no-sync scripts/generate_paper_dataset.py --family $2 --seed $3 --num-simulations $4 --groups ${@:5} \
        --output-root $D/generated/$1 --batch-size 128 --solver-batch-size 128 --gpu
    echo "$(date '+%m-%d %H:%M') GPU $gpu $1 done"
}
case $gpu in
    0)
        run jonswap_two_way jonswap_tma 2026112401 14746 $(groups jonswap_tma JONSWAP_TMA)
        run tanaka_two_way_b tanaka 2026112403 3629 $(groups tanaka TANAKA) ;;
    1)
        run tanaka_two_way_a tanaka 2026112402 11117 $(groups tanaka TANAKA) ;;
esac
