#!/usr/bin/env bash
# Kernel against JAX GL2 at the evaluation-truth law, 128 same-seed simulations per family, on GPU 1.
cd /home/johnma/dno-fno
export CUDA_VISIBLE_DEVICES=1 XLA_PYTHON_CLIENT_PREALLOCATE=false TMPDIR=/home/johnma/.cache/jax-tmp
D=outputs/kernel_dataset_20261121
for spec in "jonswap_tma deep__gamma_3p3__right_0p5 shallow__gamma_5__right_0" \
            "benjamin_feir n_c_04__delta_n_01 n_c_20__delta_n_07"; do
    set -- $spec
    for path in kernel jax; do
        start=$(date +%s)
        uv run --no-sync $D/generate_check.py $path $1 $D/check_${path}_$1 ${@:2} 2>&1 | grep -v absl
        echo "$1 $path: $(( $(date +%s) - start )) s"
    done
done
