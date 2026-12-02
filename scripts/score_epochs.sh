#!/usr/bin/env bash
# Score each epoch (>= first) of a run at T = 200 on the tuning panel $T: 32 validation-split cases per family of the
# s004 dataset (JONSWAP slope >= 0.04; Stokes and BF cases as in the x2 panel),
# JONSWAP's in proportion to its parameter groups (so ~89% two-way), never the test panel.
# Usage: scripts/score_epochs.sh <run_dir> <tag> <train_pid> <gpu> <first_epoch>
# latest_ckpt keeps only two epochs, so each full-state checkpoint is first copied to $P/<tag>_ckpts/epochE; scores
# land in $T/<tag>_epochE. Newest unscored epoch first.
# SCORER=scripts/eval_jax_panel.py scores on the JAX path, for model shapes the optimized kernel does not take.
# Exits after the pass that follows the end of training.
set -u
cd /home/johnma/dno-fno
R=$1 TAG=$2 TRAIN_PID=$3 FIRST=$5
P=outputs/jonswap_slope_panel_20261114 T=outputs/tuning_panel_s004_32_T200
S=$P/${TAG}_ckpts
FAMILIES="stokes tanaka benjamin_feir jonswap_tma"
export CUDA_VISIBLE_DEVICES=$4 TMPDIR=/home/johnma/.cache/jax-tmp XLA_PYTHON_CLIENT_PREALLOCATE=false \
    MPLCONFIGDIR=/home/johnma/.cache/dno-matplotlib UV_CACHE_DIR=/home/johnma/.cache/uv
mkdir -p $S
while true; do
    alive=1
    kill -0 $TRAIN_PID 2>/dev/null || alive=0
    for c in $R/latest_ckpt/ckpt_*; do
        E=${c##*/ckpt_}
        if ! [[ $E =~ ^[0-9]+$ ]] || [ $E -lt $FIRST ] || [ -d $S/epoch$E ] || [ ! -f $c/_CHECKPOINT_METADATA ]; then continue; fi
        sleep 15
        rm -rf $S/epoch$E.tmp && mkdir -p $S/epoch$E.tmp && cp -r $c $S/epoch$E.tmp/ || continue
        uv run --no-sync python -c "
import json
m = json.load(open('$R/latest_ckpt/metadata.json'))
json.dump({'epoch': $E, 'stats': m['stats']}, open('$S/epoch$E.tmp/metadata.json', 'w'))
" && mv $S/epoch$E.tmp $S/epoch$E || continue
    done
    for d in $(ls -d $S/epoch* 2>/dev/null | grep -E 'epoch[0-9]+$' | sort -Vr); do
        E=${d##*/epoch}
        missing=0
        for f in $FAMILIES; do [ -f $T/${TAG}_epoch$E/$f.json ] || missing=1; done
        [ $missing = 0 ] && continue
        for f in $FAMILIES; do
            uv run --no-sync ${SCORER:-scripts/eval_classical_panel.py --orders --hero-nnet 64} --families $f \
                --reference $T --output $T/${TAG}_epoch$E \
                --hero-run $R --hero-checkpoint-dir $d >> $T/${TAG}_epoch$E.log 2>&1 &
        done
        wait
        uv run --no-sync python - $E $TAG <<'EOF'
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
epoch, tag = sys.argv[1], sys.argv[2]
T = Path("outputs/tuning_panel_s004_32_T200")
errors = lambda path, order: np.array(json.load(open(path))["orders"][order]["terminal_eta_errors"], float)
geo = lambda x: np.exp(np.nanmean(np.log(x)))
groups = json.load(open(T / "jonswap_tma_summary.json"))["evaluation_source"]["selected_parameter_group_ids"]
two = np.array(["__right_0p5" in g for g in groups])
for family in ["stokes", "tanaka", "benjamin_feir", "jonswap_tma"]:
    model, m3 = errors(T / f"{tag}_epoch{epoch}/{family}.json", "hero"), errors(T / f"classical/{family}.json", "3")
    line = (f"{datetime.now():%m-%d %H:%M} {tag} epoch {epoch} {family}: finite {np.isfinite(model).sum()}/{model.size}, "
            f"median {100 * np.nanmedian(model):.3g}% (M3 {100 * np.nanmedian(m3):.3g}%), "
            f"beats M3 {np.sum(model < m3)}/{model.size}, geomean/M3 {geo(model / m3):.2f}")
    if family == "jonswap_tma":
        line += (f"; two-way {geo(model[two] / m3[two]):.2f} beats {np.sum(model[two] < m3[two])}/{two.sum()}"
                 f"; one-way {geo(model[~two] / m3[~two]):.2f} beats {np.sum(model[~two] < m3[~two])}/{(~two).sum()}")
    print(line, flush=True)
EOF
    done
    [ $alive = 0 ] && break
    sleep 20
done
echo "$(date '+%m-%d %H:%M') $TAG training process gone; scorer done"
