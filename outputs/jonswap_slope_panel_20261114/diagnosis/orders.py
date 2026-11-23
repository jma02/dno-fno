"""The learned operator's error by order in wave steepness, CPU, float64.

G(eps eta) xi = sum_n eps^n G_n(eta) xi. The analytic G0 + G1 are exact in the model, so its correction
C(eps) = sum_{n>=2} eps^n C_n. A least-squares fit of C(eps) over eps in {1/8 .. 1} (degrees 2..7) gives the model's
C_2, C_3, which are compared with the exact CS terms G_2, G_3 (M6 pad 8 return_terms); |G_4| sets M3's error.
Panel truth states every 25th frame; the model is evaluated in float64 so the small-eps fits are not rounding-limited.

    uv run --no-sync outputs/jonswap_slope_panel_20261114/diagnosis/orders.py FAMILY RUN CHECKPOINT_DIR
"""
import json
import os
import re
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = Path("/home/johnma/dno-fno")
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.model_rollout import load_run  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

jax.config.update("jax_enable_x64", True)
family, run, checkpoint_dir = sys.argv[1:4]
P = ROOT / "outputs/jonswap_slope_panel_20261114"
frames = np.arange(0, 251, 25)
with np.load(P / f"reference_four_T200/{family}_trajs.npz") as saved:
    eta, xi = (saved[key][frames] for key in ("truth_eta", "truth_xi"))
    depth, ids = saved["depths"], saved["simulation_ids"]
nf, nc, nx = eta.shape
k = np.arange(nx // 2 + 1, dtype=float)
keep = k <= nx // 8
spectrum = lambda field: np.fft.rfft(field, axis=-1)[..., keep] / nx  # noqa: E731
loaded = load_run(ROOT / run, checkpoint="best_weight_ema", checkpoint_dir=ROOT / checkpoint_dir)
assert loaded.norm_mode == "scale"
params = jax.tree_util.tree_map(lambda value: jnp.asarray(value, dtype=jnp.float64), loaded.params)
scale = np.asarray(loaded.stats["feature_absmax"], dtype=np.float64).reshape(1, 1, 2)
target_scale = float(loaded.stats["target_absmax"])


@jax.jit
def correction(eta: jax.Array, xi: jax.Array, log_depth: jax.Array) -> jax.Array:
    prediction, baseline = loaded.model.apply({"params": params}, jnp.stack((eta, xi), axis=-1) / scale,
                                              log_depth.reshape(-1, 1), return_baseline=True)
    return (prediction - baseline)[..., 0] * target_scale


eps = np.array([1 / 8, 3 / 16, 1 / 4, 3 / 8, 1 / 2, 3 / 4, 1.0])
powers = np.arange(2, 8)
design = eps[:, None] ** powers[None, :]
log_depth = jnp.log(jnp.asarray(depth))
model_terms, true_terms, full = [], [], []
for f in range(nf):
    samples = np.stack([spectrum(np.asarray(correction(jnp.asarray(e * eta[f]), jnp.asarray(xi[f]), log_depth)))
                        for e in eps])  # (eps, cases, modes)
    coefficients = np.linalg.lstsq(design, samples.reshape(len(eps), -1), rcond=None)[0]
    model_terms.append(coefficients.reshape(len(powers), nc, -1))
    full.append(samples[-1])
    true_terms.append(spectrum(np.asarray(dno_series_eval(eta[f], xi[f], k, depth[:, None], order=6, pad_factor=8,
                                                          return_terms=True))).transpose(1, 0, 2))
model_terms, true_terms, full = np.stack(model_terms, 1), np.stack(true_terms, 1), np.stack(full)  # (n, frames, cases, modes)
remainder = true_terms[2:].sum(0)
fit_check = np.linalg.norm(model_terms.sum(0) - full, axis=-1) / np.linalg.norm(full, axis=-1)
nrm = lambda x: np.linalg.norm(x, axis=-1)  # noqa: E731
geo = lambda x: float(np.exp(np.mean(np.log(x))))  # noqa: E731
if family == "jonswap_tma":
    groups = json.load(open(P / "reference_T200/jonswap_tma_summary.json"))["evaluation_source"]["selected_parameter_group_ids"]
    regime = np.array([("two" if "right_0p5" in g else "one") + "-way " + g.split("__")[0] for g in groups])
else:
    A = ROOT / "outputs/paper_dataset_jonswap_slope_20261114/arrays"
    sid = np.load(A / "simulation_id.npy", mmap_mode="r")
    lo, hi = int(np.searchsorted(sid, ids.min())), int(np.searchsorted(sid, ids.max(), side="right"))
    s, g = np.asarray(sid[lo:hi]), np.asarray(np.load(A / "parameter_group_id.npy", mmap_mode="r")[lo:hi])
    groups = [str(g[np.flatnonzero(s == i)[0]]) for i in ids]
    regime = np.array([("two" if 0 < int(m[3]) < int(m[2]) else "one") + f"-way {m[1]}"
                       for m in (re.fullmatch(r"(main|steep)_m(\d)_q(\d)", group) for group in groups)])
print(f"{family} {run} {checkpoint_dir}: polynomial fit reproduces C(1) to {np.median(fit_check):.1e} (median)")
print("regime           n   |G2|/|R|  |G3|/|R|  |G4|/|R|  err C2/|G2|  err C3/|G3|  |C4+|/|G4+|  model err/|R|  "
      "(C2-G2)/|R| (C3-G3)/|R| rest/|R|")
for r in sorted(set(regime)):
    sel = regime == r
    R = nrm(remainder[:, sel])
    g2, g3, g4 = (nrm(true_terms[n][:, sel]) for n in (2, 3, 4))
    e2 = nrm(model_terms[0][:, sel] - true_terms[2][:, sel])
    e3 = nrm(model_terms[1][:, sel] - true_terms[3][:, sel])
    rest = nrm(model_terms[2:].sum(0)[:, sel] - true_terms[4:].sum(0)[:, sel])
    total = nrm(full[:, sel] - remainder[:, sel])
    print(f"{r:16s} {sel.sum():2d}  {geo(g2 / R):.3f}    {geo(g3 / R):.3f}    {geo(g4 / R):.4f}    {geo(e2 / g2):.4f}      "
          f"{geo(e3 / g3):.4f}      {geo(nrm(model_terms[2:].sum(0)[:, sel]) / nrm(true_terms[4:].sum(0)[:, sel])):.2f}"
          f"         {geo(total / R):.4f}         {geo(e2 / R):.4f}      {geo(e3 / R):.4f}     {geo(rest / R):.4f}")
np.savez(P / f"diagnosis/orders_{family}_{Path(checkpoint_dir).name}.npz", model_terms=model_terms, true_terms=true_terms,
         full=full, regime=regime)
