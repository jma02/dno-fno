"""How much of the learned operator's error lies along the two halves of the exact G2, per regime. CPU, float64.

G2 xi = S + N with the local sandwich S = 1/2 (dxx(eta^2 G0 xi) + G0(eta^2 dxx xi)) and the nested term
N = G0(eta G0(eta G0 xi)) (checked against dno_series_eval's term 2). Ordinary branches M[phi(eta) M[xi]] can form S;
only the nested block's M[eta N[eta M[xi]]] can form N. The model error e = G_net - G_M6 (float64 network) is
regressed per state on (S, N); the explained energy fractions are reported, plus |S|, |N| relative to |G2|.

    uv run --no-sync outputs/jonswap_slope_panel_20261114/diagnosis/g2_parts.py FAMILY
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

from solver.evals.model_rollout import load_run  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

jax.config.update("jax_enable_x64", True)
family = sys.argv[1]
P = ROOT / "outputs/jonswap_slope_panel_20261114"
frames = np.arange(0, 251, 25)
with np.load(P / f"reference_four_T200/{family}_trajs.npz") as saved:
    eta, xi = (saved[key][frames] for key in ("truth_eta", "truth_xi"))
    depth = saved["depths"]
regime = np.load(P / f"diagnosis/orders_{family}_epoch60.npz")["regime"]
nf, nc, nx = eta.shape
k = np.arange(nx // 2 + 1, dtype=float)
keep = k <= nx // 8
g0 = k[None] * np.tanh(k[None] * depth[:, None])
pad = 8 * nx


def apply(symbol: np.ndarray, field: np.ndarray) -> np.ndarray:
    """Fourier multiplier on a field sampled on the fine grid (dealiased products)."""
    n = field.shape[-1]
    kk = np.arange(n // 2 + 1, dtype=float)
    return np.fft.irfft(symbol(kk) * np.fft.rfft(field, axis=-1), n=n, axis=-1)


def fine(field: np.ndarray) -> np.ndarray:
    return np.fft.irfft(np.fft.rfft(field, axis=-1), n=pad, axis=-1) * (pad / nx)


def coarse_spectrum(field: np.ndarray) -> np.ndarray:
    return np.fft.rfft(field, axis=-1)[..., :nx // 2 + 1][..., keep] / pad


loaded = load_run(ROOT / "outputs/c27_nested_b16_jonswap_slope_20261114", checkpoint="best_weight_ema",
                  checkpoint_dir=P / "retrain_ckpts/epoch60")
params = jax.tree_util.tree_map(lambda value: jnp.asarray(value, dtype=jnp.float64), loaded.params)
scale = np.asarray(loaded.stats["feature_absmax"], dtype=np.float64).reshape(1, 1, 2)
target_scale = float(loaded.stats["target_absmax"])
net = jax.jit(lambda e, x, ld: loaded.model.apply({"params": params}, jnp.stack((e, x), axis=-1) / scale,
                                                  ld.reshape(-1, 1))[..., 0] * target_scale)
log_depth = jnp.log(jnp.asarray(depth))
h = depth[:, None]
G0 = lambda f: apply(lambda kk: kk * np.tanh(kk * h), f)  # noqa: E731
DXX = lambda f: apply(lambda kk: -kk**2 + 0 * h, f)  # noqa: E731
rows = []
for f in range(nf):
    e_f, x_f = fine(eta[f]), fine(xi[f])
    S = 0.5 * (DXX(e_f**2 * G0(x_f)) + G0(e_f**2 * DXX(x_f)))
    N = G0(e_f * G0(e_f * G0(x_f)))
    S_hat, N_hat = coarse_spectrum(S), coarse_spectrum(N)
    terms = np.asarray(dno_series_eval(eta[f], xi[f], k, depth[:, None], order=6, pad_factor=8, return_terms=True))
    spectrum = lambda field: np.fft.rfft(field, axis=-1)[..., keep] / nx  # noqa: E731
    g2 = spectrum(terms[:, 2])
    truth = spectrum(terms.sum(axis=1))
    err = spectrum(np.asarray(net(jnp.asarray(eta[f]), jnp.asarray(xi[f]), log_depth))) - truth
    err = err - err[..., :1] * (np.arange(err.shape[-1]) == 0)  # mean is free
    for c in range(nc):
        check = min(np.linalg.norm(S_hat[c] + N_hat[c] - g2[c]), np.linalg.norm(S_hat[c] - N_hat[c] - g2[c]),
                    np.linalg.norm(-S_hat[c] + N_hat[c] - g2[c])) / np.linalg.norm(g2[c])
        basis = np.stack([S_hat[c], N_hat[c]], axis=1)
        basis_ri = np.concatenate([basis.real, basis.imag])
        target = np.concatenate([err[c].real, err[c].imag])
        coef, *_ = np.linalg.lstsq(basis_ri, target, rcond=None)
        fit_s = basis_ri[:, :1] @ np.linalg.lstsq(basis_ri[:, :1], target, rcond=None)[0]
        fit_n = basis_ri[:, 1:] @ np.linalg.lstsq(basis_ri[:, 1:], target, rcond=None)[0]
        energy = np.sum(target**2)
        rows.append((c, check, np.sum((basis_ri @ coef) ** 2) / energy, np.sum(fit_s**2) / energy,
                     np.sum(fit_n**2) / energy, np.linalg.norm(S_hat[c]) / np.linalg.norm(g2[c]),
                     np.linalg.norm(N_hat[c]) / np.linalg.norm(g2[c]), np.linalg.norm(S_hat[c] + N_hat[c] - g2[c])
                     / np.linalg.norm(g2[c])))
rows = np.array(rows)
print(f"{family}: G2 = S + N check, median relative residual {np.median(rows[:, 7]):.1e} "
      f"(best of sign variants {np.median(rows[:, 1]):.1e})")
print("regime            n  err energy explained by S and N | S alone | N alone   |S|/|G2|  |N|/|G2|")
for r in sorted(set(regime)):
    sel = np.isin(rows[:, 0], np.flatnonzero(regime == r))
    print(f"{r:16s} {int(sel.sum() / nf):2d}   {np.median(rows[sel, 2]):.3f}        {np.median(rows[sel, 3]):.3f}     "
          f"{np.median(rows[sel, 4]):.3f}        {np.median(rows[sel, 5]):6.1f}   {np.median(rows[sel, 6]):6.1f}")
