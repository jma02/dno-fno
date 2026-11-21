#!/usr/bin/env bash
# Whole-dataset regeneration of the trajectory families with the batched FP64 kernel at the evaluation-truth law
# (M6, 1024 points, |k| <= 128). 18,432 simulations per family; JONSWAP and Tanaka 80% two-way (14,746 / 3,686).
# Tanaka's first 9,719 two-way simulations come from outputs/twoway_dataset_20261120/tanaka.sh (same law and kernel).
# Two streams on GPU 1:  ./generate.sh jonswap  and  ./generate.sh tanaka_bf
set -eu
cd /home/johnma/dno-fno
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR=/home/johnma/.cache/jax-tmp
D=outputs/kernel_dataset_20261121
groups() {
    uv run --no-sync python -c "
import re, sys
from solver.gen_data.${1}_sampling import ${2}_PARAMETER_GROUPS as G
two = lambda g: g.endswith('__right_0p5') or bool((m := re.fullmatch(r'main_m(\d)_q(\d)', g)) and 0 < int(m[2]) < int(m[1]))
print(' '.join(g for g in G if two(g) == (sys.argv[1] == 'two')))" $3 2>/dev/null
}
run() {  # name family seed count groups...
    echo "$(date '+%m-%d %H:%M') $1 start"
    uv run --no-sync scripts/generate_paper_dataset.py --family $2 --seed $3 --num-simulations $4 --groups ${@:5} \
        --output-root $D/generated/$1 --batch-size 128 --solver-batch-size 128 --gpu
    echo "$(date '+%m-%d %H:%M') $1 done"
}
case $1 in
    jonswap)
        run jonswap_two_way jonswap_tma 2026112104 14746 $(groups jonswap_tma JONSWAP_TMA two)
        run jonswap_one_way jonswap_tma 2026112105 3686 $(groups jonswap_tma JONSWAP_TMA one) ;;
    tanaka_bf)
        run tanaka_two_way tanaka 2026112102 5027 $(groups tanaka TANAKA two)
        run tanaka_one_way tanaka 2026112103 3686 $(groups tanaka TANAKA one)
        run benjamin_feir benjamin_feir 2026112106 18432 $(groups benjamin_feir BENJAMIN_FEIR one) ;;
esac
