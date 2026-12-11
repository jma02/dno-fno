"""Tanaka 21: restart the paper NN and M6 from the same saved states at t=780 and compare to t=840."""
import json
import os
import sys
from functools import partial
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scripts.benchmark_classical import classical_hat  # noqa: E402
from scripts.classical_optimized import hero_network, optimized_rollout, pad_trunk  # noqa: E402
from solver.evals.model_rollout import load_run  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
PANEL = ROOT / "outputs/test_panel_s004_32_T1000"
TAG = "s004_c45_had0_normuon_fb_d384_e10_f32"
with np.load(PANEL / "model/tanaka_trajs.npz") as model, np.load(PANEL / "reference/tanaka_trajs.npz") as ref:
    times = model["times"]
    i, j = np.searchsorted(times, [780, 840])
    grid = times[i:j+1]
    depth = model["depths"][21:22]
    assert model["simulation_ids"][21] == ref["simulation_ids"][21] == 9643650
    original = [ti.State(*(jnp.asarray(z[prefix+s][i:j+1, 21]) for s in ("eta", "xi")))
                for z, prefix in ((model, ""), (ref, "truth_"))]
initial = [ti.State(*(a[0] for a in state)) for state in original]
# A diagnostic perturbation only: remove upper-half modes once, in both eta and xi.
initial.append(ti.State(*(jnp.asarray(np.fft.irfft(np.fft.rfft(a) * (np.arange(513) <= 64), n=1024))
                          for a in initial[0])))
hero = pad_trunk(load_run(ROOT / f"outputs/c27_nested_b16_{TAG}", checkpoint="best_weight_ema",
                          checkpoint_dir=ROOT / f"outputs/jonswap_slope_panel_20261114/{TAG}_ckpts/epoch10"))


@jax.jit
def neural(state: ti.State, h: jax.Array) -> ti.State:
    p = ti.make_solver_params(1024, 2*np.pi, h[:, None], dno_order=1, pad_factor=1, filter_fraction=0.25)
    predict = partial(classical_hat, k=p.k[:513], g0=p.g0[..., :513], nx=1024, order=1, pad_factor=1,
                      backend="interleaved_cufftdx", precision="fp64")
    out = optimized_rollout(state, jnp.asarray(grid), params=p, substeps=80, predict_hat=predict,
                            network=hero_network(hero, jnp.log(h)), nnet=64)
    return ti.State(out["eta"][:, 0], out["xi"][:, 0])


@jax.jit
def classical(state: ti.State, h: jax.Array, grid: jax.Array) -> ti.State:
    p = ti.make_solver_params(1024, 2*np.pi, h[:, None], dno_order=6, pad_factor=8, filter_fraction=0.25)
    out = ti.rollout(state, grid, p, save_gxi=False, substeps_per_interval=80,
                     method="gl2_if", implicit_iterations=4, zero_mean_xi=True)
    return ti.State(out["eta"], out["xi"])


def stats(state: ti.State) -> dict:
    eta, xi = (np.asarray(a) for a in state)
    finite = np.isfinite(eta).all(-1) & np.isfinite(xi).all(-1)
    failed = np.flatnonzero(~finite)
    last = failed[0] - 1 if failed.size else len(eta) - 1
    power = abs(np.fft.rfft(eta[last]))**2
    return dict(first_nonfinite_t=float(grid[failed[0]]) if failed.size else None,
                last_finite_t=float(grid[last]), last_upper_band_share=float(power[65:129].sum() / power[1:129].sum()))


names = ["NN_state", "M6_state", "NN_state_lowpass64"]
records = {"archived_NN": stats(original[0]), "archived_M6": stats(original[1])}
for label, state in zip(names, initial, strict=True):
    values = neural(ti.State(*(jnp.asarray(a[None]) for a in state)), jnp.asarray(depth))
    records[f"NN_from_{label}"] = stats(values)
    print(label, "NN:", records[f"NN_from_{label}"], flush=True)
both = ti.State(*(jnp.stack(arrays) for arrays in zip(*initial[:2], strict=True)))
m6 = classical(both, jnp.asarray(np.repeat(depth, 2)), jnp.asarray(grid))
for col, label in enumerate(names[:2]):
    values = ti.State(*(a[:, col] for a in m6))
    records[f"M6_from_{label}"] = stats(values)
    if col == 1:
        np.testing.assert_allclose(values.eta, original[1].eta, atol=2e-8, rtol=1e-6)
    print(label, "M6:", records[f"M6_from_{label}"], flush=True)
(PANEL / "tanaka_case21_restarts.json").write_text(json.dumps(records, indent=2, allow_nan=False) + "\n")
