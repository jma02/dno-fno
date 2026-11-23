"""Train vs test one-step fit of the epoch-60 retrain per regime, against CS M3, on the old dataset it trained on. CPU.

    uv run --no-sync outputs/jonswap_slope_panel_20261114/diagnosis/trainfit60.py FAMILY
"""
import os
import re
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = Path("/home/johnma/dno-fno")
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.model_rollout import build_predict_gxi_batched, load_run  # noqa: E402
from solver.gen_data.pipeline.types import PhysicalFamilyId  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

jax.config.update("jax_enable_x64", True)
family = sys.argv[1]
A = ROOT / "outputs/paper_dataset_jonswap_slope_20261114/arrays"
P = ROOT / "outputs/jonswap_slope_panel_20261114"
family_ids = np.load(A / "family_id.npy", mmap_mode="r")
block = np.flatnonzero(family_ids == int(PhysicalFamilyId[family.upper()]))
rows = np.arange(block[0], block[-1] + 1)
groups = np.load(A / "parameter_group_id.npy", mmap_mode="r")[rows].astype(str)
split = np.load(A / "dataset_split.npy", mmap_mode="r")[rows]
if family == "jonswap_tma":
    regime = np.array([("two" if "right_0p5" in g else "one") + "-way " + g.split("__")[0] for g in groups])
else:
    regime = np.array([("two" if 0 < int(m[3]) < int(m[2]) else "one") + f"-way {m[1]}"
                       for m in (re.fullmatch(r"(main|steep)_m(\d)_q(\d)", g) for g in groups)])
rng = np.random.default_rng(0)
picked, labels = [], []
for r in sorted(set(regime)):
    for part in ("train", "test"):
        pool = np.flatnonzero((split == part) & (regime == r))
        chosen = np.sort(rng.choice(pool, size=min(96, pool.size), replace=False))
        picked.append(rows[chosen])
        labels += [f"{r} {part}"] * chosen.size
picked, labels = np.concatenate(picked), np.array(labels)
load = lambda name: np.asarray(np.load(A / f"{name}.npy", mmap_mode="r")[picked], dtype=np.float64)  # noqa: E731
eta, xi, depth = load("eta"), load("xi"), load("depth")
nx = eta.shape[-1]
k = np.arange(nx // 2 + 1, dtype=float)
keep = k <= nx // 8
spectrum = lambda field: np.fft.rfft(field, axis=-1)[..., keep] / nx  # noqa: E731
chunks = np.array_split(np.arange(eta.shape[0]), 24)
terms = np.concatenate([np.asarray(dno_series_eval(eta[s], xi[s], k, depth[s, None], order=6, pad_factor=8,
                                                   return_terms=True)) for s in chunks])
truth = spectrum(terms.sum(axis=1))
m3 = spectrum(terms[:, :4].sum(axis=1))
remainder = spectrum(terms[:, 2:].sum(axis=1))
predict = build_predict_gxi_batched(load_run(ROOT / "outputs/c27_nested_b16_jonswap_slope_20261114",
                                             checkpoint="best_weight_ema", checkpoint_dir=P / "retrain_ckpts/epoch60"))
model = spectrum(np.concatenate([np.asarray(predict(eta[s], xi[s], np.log(depth[s]))) for s in chunks]))
R = np.linalg.norm(remainder, axis=-1)
e_model = np.linalg.norm(model - truth, axis=-1) / R
e_m3 = np.linalg.norm(m3 - truth, axis=-1) / R
geo = lambda x: float(np.exp(np.mean(np.log(x))))  # noqa: E731
print(f"{family} retrain epoch 60, one-step error / |G - G0 - G1| (float32 model as deployed in JAX)")
for label in dict.fromkeys(labels):
    sel = labels == label
    print(f"  {label:24s} n {sel.sum():3d}  model {geo(e_model[sel]):.4f}  M3 {geo(e_m3[sel]):.4f}  "
          f"model/M3 {geo(e_model[sel] / e_m3[sel]):.2f}")
