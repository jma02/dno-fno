"""Is the learned operator's flat one-step error a float32 floor or a fit floor? CPU.

On the panel truth states (every 10th frame), compares the model evaluated as deployed (float32 network) with the same
weights in float64, against CS M6 pad 8. Also reports how each error scales with the nonlinear remainder G - G0 - G1.

    uv run --no-sync outputs/jonswap_slope_panel_20261114/diagnosis/floor.py FAMILY
"""
import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = Path("/home/johnma/dno-fno")
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.model_rollout import build_predict_gxi_batched, load_run  # noqa: E402

jax.config.update("jax_enable_x64", True)
family = sys.argv[1]
P = ROOT / "outputs/jonswap_slope_panel_20261114"
d = np.load(P / f"diagnosis/operator_bands_{family}.npz")
frames = d["frames"]
with np.load(P / f"reference_four_T200/{family}_trajs.npz") as saved:
    eta, xi = (saved[key][frames] for key in ("truth_eta", "truth_xi"))
    depth = saved["depths"]
nf, nc, nx = eta.shape
keep = np.arange(nx // 2 + 1) <= nx // 8
spectrum = lambda field: np.fft.rfft(field, axis=-1)[..., keep] / nx  # noqa: E731
truth = d["truth"]
norm = np.linalg.norm(truth, axis=-1)
loaded = load_run(ROOT / "outputs/c27_nested_b16_jonswap_slope_20261114", checkpoint="best_weight_ema",
                  checkpoint_dir=P / "retrain_ckpts/epoch60")
f32 = build_predict_gxi_batched(loaded)
params64 = jax.tree_util.tree_map(lambda value: jnp.asarray(value, dtype=jnp.float64), loaded.params)
scale = np.asarray(loaded.stats["feature_absmax"], dtype=np.float64).reshape(1, 1, 2)
scale = np.where(scale > 0, scale, 1.0)
target_scale = float(loaded.stats["target_absmax"]) or 1.0


@jax.jit
def f64(eta: jax.Array, xi: jax.Array, log_depth: jax.Array) -> jax.Array:
    features = jnp.stack((eta, xi), axis=-1) / scale
    out = loaded.model.apply({"params": params64}, features, log_depth.reshape(-1, 1))[..., 0] * target_scale
    return out - out.mean(axis=-1, keepdims=True)


assert loaded.norm_mode == "scale"
log_depth = jnp.log(jnp.asarray(depth))
geo = lambda x: float(np.exp(np.mean(np.log(x))))  # noqa: E731
errors = {}
for name, predict in (("float32", f32), ("float64", f64)):
    g = np.stack([np.asarray(predict(jnp.asarray(eta[f]), jnp.asarray(xi[f]), log_depth)) for f in range(nf)])
    errors[name] = np.linalg.norm(spectrum(g) - truth, axis=-1) / norm
rem = np.linalg.norm(d["remainder"], axis=-1) / norm
m3 = np.linalg.norm(d["error_M3"], axis=-1) / norm
print(f"{family}: one-step relative error, geomean over states: float32 {geo(errors['float32']):.3e}, "
      f"float64 {geo(errors['float64']):.3e}, M3 {geo(m3):.3e}; |G-G0-G1|/|G| {geo(rem):.3e}")
for name, e in (("float32", errors["float32"]), ("float64", errors["float64"]), ("M3", m3)):
    slope = np.polyfit(np.log(rem.ravel()), np.log(e.ravel()), 1)[0]
    print(f"  {name}: log-log slope of error vs remainder {slope:.2f}; error/remainder geomean {geo(e / rem):.3e}; "
          f"per-case spread (max/min of case geomeans) {np.ptp(np.log(np.exp(np.mean(np.log(e), 0)))):.2f} nats")
quantiles = np.quantile(rem, [0, 0.25, 0.5, 0.75, 1])
for lo, hi in zip(quantiles[:-1], quantiles[1:]):
    sel = (rem >= lo) & (rem <= hi)
    print(f"  remainder {lo:.1e}-{hi:.1e}: float32 {geo(errors['float32'][sel]):.2e}  float64 {geo(errors['float64'][sel]):.2e}"
          f"  M3 {geo(m3[sel]):.2e}  float32/remainder {geo(errors['float32'][sel] / rem[sel]):.3f}")

# Hybrid: analytic G0 + G1 in float64 from the unrounded state, learned correction from the float32 network.
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

k = jnp.arange(nx // 2 + 1, dtype=jnp.float64)
params32 = loaded.params


@jax.jit
def hybrid(eta: jax.Array, xi: jax.Array, log_depth: jax.Array) -> jax.Array:
    features = (jnp.stack((eta, xi), axis=-1) / scale).astype(jnp.float32)
    prediction, baseline = loaded.model.apply({"params": params32}, features, log_depth.reshape(-1, 1).astype(jnp.float32),
                                              return_baseline=True)
    correction = (prediction - baseline)[..., 0].astype(jnp.float64) * target_scale
    g = dno_series_eval(eta, xi, k, jnp.exp(log_depth)[:, None], order=1, pad_factor=8) + correction
    return g - g.mean(axis=-1, keepdims=True)


g = np.stack([np.asarray(hybrid(jnp.asarray(eta[f]), jnp.asarray(xi[f]), log_depth)) for f in range(nf)])
errors["hybrid"] = np.linalg.norm(spectrum(g) - truth, axis=-1) / norm
print(f"hybrid (float64 G0+G1, float32 correction): {geo(errors['hybrid']):.3e}")
regime = np.load(P / f"diagnosis/orders_{family}_epoch60.npz")["regime"]
for r in sorted(set(regime)):
    sel = regime == r
    print(f"  {r:16s} float32 {geo(errors['float32'][:, sel]):.2e}  hybrid {geo(errors['hybrid'][:, sel]):.2e}  M3 {geo(m3[:, sel]):.2e}  hybrid/M3 {geo(errors['hybrid'][:, sel] / m3[:, sel]):.2f}")
for lo, hi in zip(quantiles[:-1], quantiles[1:]):
    sel = (rem >= lo) & (rem <= hi)
    print(f"  remainder {lo:.1e}-{hi:.1e}: hybrid {geo(errors['hybrid'][sel]):.2e}")
