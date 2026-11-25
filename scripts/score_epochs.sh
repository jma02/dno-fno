#!/usr/bin/env bash
# Score each epoch (>= first) of a slope-law run on the four 32-case paper panels at T = 200.
# Usage: scripts/score_epochs.sh <run_dir> <tag> <train_pid> <gpu> <first_epoch>
# latest_ckpt keeps only two epochs, so each full-state checkpoint is first copied to $P/<tag>_ckpts/epochE; panels
# land in $P/<tag>_epochE. Newest unscored epoch first. Tag "retrain" continues the hero's series and redraws the
# 14e-style plot; other tags also print the per-case ratio to the hero line at the same epoch (same data order).
# SCORER=scripts/eval_jax_panel.py scores on the JAX path, for model shapes the optimized kernel does not take.
# Exits after the pass that follows the end of training.
set -u
cd /home/johnma/dno-fno
R=$1 TAG=$2 TRAIN_PID=$3 FIRST=$5
P=outputs/jonswap_slope_panel_20261114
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
        for f in $FAMILIES; do [ -f $P/${TAG}_epoch$E/$f.json ] || missing=1; done
        [ $missing = 0 ] && continue
        for f in $FAMILIES; do
            uv run --no-sync ${SCORER:-scripts/eval_classical_panel.py --orders --hero-nnet 64} --families $f \
                --reference $P/reference_four_T200 --output $P/${TAG}_epoch$E \
                --hero-run $R --hero-checkpoint-dir $d >> $P/${TAG}_epoch$E.log 2>&1 &
        done
        wait
        uv run --no-sync python - $E $TAG <<'EOF'
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np
epoch, tag = sys.argv[1], sys.argv[2]
P = Path("outputs/jonswap_slope_panel_20261114")
errors = lambda path, order: np.array(json.load(open(path))["orders"][order]["terminal_eta_errors"], float)
geo = lambda x: np.exp(np.nanmean(np.log(x)))
groups = json.load(open(P / "reference_T200/jonswap_tma_summary.json"))["evaluation_source"]["selected_parameter_group_ids"]
two = np.array(["__right_0p5" in g for g in groups])
for family in ["stokes", "tanaka", "benjamin_feir", "jonswap_tma"]:
    paper = P / "classical_T200_lag/jonswap_tma.json" if family == "jonswap_tma" else Path(f"outputs/final_paper_classical_kernel_T200_lag/{family}.json")
    model, m3 = errors(P / f"{tag}_epoch{epoch}/{family}.json", "hero"), errors(paper, "3")
    line = (f"{datetime.now():%m-%d %H:%M} {tag} epoch {epoch} {family}: finite {np.isfinite(model).sum()}/32, "
            f"median {100 * np.nanmedian(model):.3g}% (M3 {100 * np.nanmedian(m3):.3g}%), beats M3 {np.sum(model < m3)}/32, "
            f"geomean/M3 {geo(model / m3):.2f}")
    if family == "jonswap_tma":
        line += (f"; two-way {geo(model[two] / m3[two]):.2f} beats {np.sum(model[two] < m3[two])}/{two.sum()}"
                 f"; one-way {geo(model[~two] / m3[~two]):.2f} beats {np.sum(model[~two] < m3[~two])}/{(~two).sum()}")
    hero = P / f"retrain_epoch{epoch}/{family}.json"
    if tag != "retrain" and hero.exists():
        paired = model / errors(hero, "hero")
        line += f"; vs retrain epoch {epoch} {geo(paired):.2f} (better {np.sum(paired < 1)}/32)"
        if family == "jonswap_tma":
            line += f", two-way {geo(paired[two]):.2f}, one-way {geo(paired[~two]):.2f}"
    print(line, flush=True)
EOF
        [ $TAG = retrain ] && uv run --no-sync temp-paper-plots/retrain_runtime.py > /dev/null
    done
    [ $alive = 0 ] && break
    sleep 20
done
echo "$(date '+%m-%d %H:%M') $TAG training process gone; scorer done"
