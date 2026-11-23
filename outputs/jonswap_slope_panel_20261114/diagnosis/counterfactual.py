"""Which part of the learned operator's error drives the T = 200 rollout error? Counterfactual rollouts on the panel.

Each configuration integrates the 32 panel cases with the eval protocol (FP64 GL2, dt 0.8 / 80 substeps, filter 0.25)
and a hybrid operator G = G_net + P (G_M6 - G_net), where P keeps one wavenumber band of each case (bands relative to
the case's spectral centroid k_c of eta(0)): "low" k < k_c/2, "peak" k_c/2 <= k < 3 k_c/2, "high" k >= 3 k_c/2.
"net" is the model alone, "M6" is P = 1 (must reproduce the reference), "M3" is CS M3 alone (must reproduce the panel). "scaleA" is G_M6 + A (G_net - G_M6): the model's operator error
shrunk by A. "bandA-B" fixes A k_c <= k < B k_c (B may be inf). "nogain" / "noquad" remove, per mode, the part of
the model's error in phase with G_M6 (a frequency error) / in quadrature with it (amplitude growth or decay).

    uv run --no-sync outputs/jonswap_slope_panel_20261114/diagnosis/counterfactual.py FAMILY RUN CHECKPOINT_DIR TAG \
        [CONFIG ...]
"""
import sys
import time
from pathlib import Path

ROOT = Path("/home/johnma/dno-fno")
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.model_rollout import build_predict_gxi_batched, load_run, rollout_surrogate  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

jax.config.update("jax_enable_x64", True)
family, run, checkpoint_dir, tag = sys.argv[1:5]
configs = sys.argv[5:] or ["net", "low", "peak", "high"]
P = ROOT / "outputs/jonswap_slope_panel_20261114"
with np.load(P / f"reference_four_T200/{family}_trajs.npz") as saved:
    truth_eta, truth_xi, depth_values, times = (saved[key] for key in ("truth_eta", "truth_xi", "depths", "times"))
nf, nc, nx = truth_eta.shape
k = jnp.arange(nx // 2 + 1, dtype=jnp.float64)
power = np.abs(np.fft.rfft(truth_eta[0], axis=-1)) ** 2
power[:, 0] = 0
centroid = (power * np.arange(nx // 2 + 1)).sum(-1) / power.sum(-1)
bands = {"low": (0, 0.5), "peak": (0.5, 1.5), "high": (1.5, np.inf)}
depth = jnp.asarray(depth_values, dtype=jnp.float64)[:, None]
log_depth = jnp.log(jnp.asarray(depth_values, dtype=jnp.float64))
params = ti.make_solver_params(nx, 2 * np.pi, depth, filter_fraction=0.25)
net = build_predict_gxi_batched(load_run(Path(run), checkpoint="best_weight_ema", checkpoint_dir=Path(checkpoint_dir)))
initial = ti.State(jnp.asarray(truth_eta[0]), jnp.asarray(truth_xi[0]))
results = {"centroid": centroid}
for config in configs:
    if config == "M3":
        def predict(eta: jax.Array, xi: jax.Array) -> jax.Array:
            return dno_series_eval(eta, xi, k, depth, order=3, pad_factor=8)
    else:
        low, high = bands.get(config, (0, np.inf) if config == "M6" else (0, 0))
        if config.startswith("band"):  # bandA-B: A k_c <= k < B k_c
            low, high = map(float, config.removeprefix("band").split("-"))
        modes = np.arange(nx // 2 + 1)[None, :]
        mask = jnp.asarray((modes >= low * centroid[:, None]) & (modes < high * centroid[:, None]), dtype=jnp.float64)

        def predict(eta: jax.Array, xi: jax.Array, mask: jax.Array = mask) -> jax.Array:
            g_net = net(eta, xi, log_depth)
            if config == "net":
                return g_net
            g_true = dno_series_eval(eta, xi, k, depth, order=6, pad_factor=8)
            if config.startswith("scale"):
                return g_true + float(config.removeprefix("scale")) * (g_net - g_true)
            if config in ("nogain", "noquad"):
                g_hat, e_hat = jnp.fft.rfft(g_true, axis=-1), jnp.fft.rfft(g_net - g_true, axis=-1)
                ratio = e_hat * jnp.conj(g_hat) / (jnp.abs(g_hat) ** 2 + 1e-300)
                part = (jnp.real(ratio) if config == "nogain" else 1j * jnp.imag(ratio)) * g_hat
                return g_net - jnp.fft.irfft(part, n=nx, axis=-1)
            return g_net + jnp.fft.irfft(jnp.fft.rfft(g_true - g_net, axis=-1) * mask, n=nx, axis=-1)

    started = time.perf_counter()
    out = jax.jit(lambda: rollout_surrogate(initial, jnp.asarray(times), params, predict, substeps=80))()
    eta = np.asarray(out["eta"])
    error = np.linalg.norm(eta - truth_eta, axis=-1) / np.linalg.norm(truth_eta, axis=-1)
    results[config] = error
    print(f"{family} {tag} {config}: {time.perf_counter() - started:.0f} s; T=200 error median {np.median(error[-1]):.3e}, "
          f"geomean {np.exp(np.mean(np.log(error[-1]))):.3e}", flush=True)
    np.savez(P / f"diagnosis/counterfactual_{family}_{tag}.npz", **results)
