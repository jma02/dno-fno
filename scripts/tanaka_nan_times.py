"""Locate the first NaN in the accepted (eta, xi) state, not an energy-drift threshold.

On the panel GPU, run `uv run --no-sync scripts/tanaka_nan_times.py` after eval_long_panel.py.
Use `--family stokes` for the Stokes cases instead of Tanaka.
Replay the NN from frame zero with per-internal-step output. Replay M6 locally around recorded
NaNs, and continue its surviving case 21 from the stored T=1000 state until NaN or --until.
"""
import argparse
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
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--until", type=int, default=5000, help="Maximum time for case 21, in multiples of four.")
parser.add_argument("--family", choices=("stokes", "tanaka"), default="tanaka")
args = parser.parse_args()
if args.until <= 1000 or args.until % 4:
    parser.error("--until must be a multiple of four greater than 1000")
family = args.family
failures = json.loads((PANEL / "model_stability.json").read_text())["families"][family]["failures"]
CASES = [f["index"] for f in failures if f["reason"] == "nonfinite"]
with np.load(PANEL / "reference" / f"{family}_trajs.npz") as z:
    ref = ti.State(*(z[f"truth_{s}"][:, CASES] for s in ("eta", "xi")))
    times, depths, ids = z["times"], z["depths"][CASES], z["simulation_ids"][CASES]
with np.load(PANEL / "model" / f"{family}_trajs.npz") as z:
    model = ti.State(*(z[s][:, CASES] for s in ("eta", "xi")))
    np.testing.assert_array_equal(z["simulation_ids"][CASES], ids)
scores = json.loads((PANEL / "scores" / f"{family}.json").read_text())
result = {c: {"simulation_id": int(i), "m6_drift_t": scores["first_reference_invalid_t"][c]}
          for c, i in zip(CASES, ids, strict=True)}
hero = pad_trunk(load_run(ROOT / f"outputs/c27_nested_b16_{TAG}", checkpoint="best_weight_ema",
                          checkpoint_dir=ROOT / f"outputs/jonswap_slope_panel_20261114/{TAG}_ckpts/epoch10"))


def save() -> None:
    temp = PANEL / f"{family}_nan_times.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    temp.replace(PANEL / f"{family}_nan_times.json")


@jax.jit
def dense_model(state: ti.State, depth: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    p = ti.make_solver_params(1024, 2*np.pi, depth[:, None], dno_order=1, pad_factor=1, filter_fraction=0.25)
    saved = partial(classical_hat, k=p.k[:513], g0=p.g0[..., :513], nx=1024, order=1,
                    pad_factor=1, backend="interleaved_cufftdx", precision="fp64")
    fields = optimized_rollout(state, jnp.asarray(times), params=p, substeps=80, predict_hat=saved,
                               network=hero_network(hero, jnp.log(depth)), save_every_step=True)
    e, x = fields["eta"][:, 0], fields["xi"][:, 0]
    return e[::80], x[::80], jnp.isnan(e).any(-1) | jnp.isnan(x).any(-1)


@jax.jit
def m6(state: ti.State, depth: jax.Array, grid: jax.Array) -> tuple[ti.State, jax.Array]:
    p = ti.make_solver_params(1024, 2*np.pi, depth[:, None], dno_order=6, pad_factor=8, filter_fraction=0.25)

    def interval(state: ti.State, data: tuple[jax.Array, jax.Array]) -> tuple[ti.State, jax.Array]:
        t, dt = data

        def step(state: ti.State, i: jax.Array) -> tuple[ti.State, jax.Array]:
            next_state = ti.project_zero_mean_xi(ti.gauss_legendre_2_if_step(state, t + dt*i, dt, p, iterations=4))
            return next_state, jnp.isnan(next_state.eta).any() | jnp.isnan(next_state.xi).any()

        return jax.lax.scan(step, state, jnp.arange(80))

    return jax.lax.scan(interval, state, (grid[:-1], jnp.diff(grid)/80))


for col, case in enumerate(CASES):
    def state_at(frame: int) -> ti.State:
        return ti.State(*(jnp.asarray(a[frame, col:col+1]) for a in ref))

    h = jnp.asarray(depths[col:col+1])
    frame = int(np.flatnonzero(np.isnan(model.eta[:, col]).any(-1) | np.isnan(model.xi[:, col]).any(-1))[0])
    e, x, nan = map(np.asarray, dense_model(state_at(0), h))
    for actual, archived in zip((e, x), model, strict=True):
        np.testing.assert_array_equal(actual, archived[:, col])
    s = int(np.flatnonzero(nan)[0])
    assert (frame-1)*80 < s <= frame*80
    result[case]["nn_nan_t"] = s / 100
    result[case]["nn_first_nan_frame_t"] = round(float(times[frame]), 1)
    failures = np.flatnonzero(np.isnan(ref.eta[:, col]).any(-1) | np.isnan(ref.xi[:, col]).any(-1))
    end = int(failures[0]) if failures.size else len(times)-1
    # Check the restart against the last finite frame before tracing the failing interval.
    last_good = end - int(bool(failures.size))
    replay, _ = m6(state_at(last_good-1), h, jnp.asarray(times[last_good-1:last_good+1]))
    for a, b in zip(replay, ref, strict=True):
        np.testing.assert_allclose(np.asarray(a)[0], b[last_good, col], atol=1e-10, rtol=1e-9)
    if failures.size:
        hits = []
        for begin in (end-2, end-1):
            _, flags = m6(state_at(begin), h, jnp.asarray(times[begin:end+1]))
            hits.append(begin*80 + 1 + int(np.flatnonzero(np.asarray(flags))[0]))
        assert hits[0] == hits[1] and (end-1)*80 < hits[0] <= end*80
        result[case]["m6_nan_t"] = hits[0] / 100
        result[case]["m6_first_nan_frame_t"] = round(float(times[end]), 1)
    else:
        result[case].update(m6_nan_t=None, m6_finite_through=float(times[-1]))
    print(f"case {case}: {result[case]}", flush=True)
    save()

if family != "tanaka":
    sys.exit(0)
col = CASES.index(21)
state = ti.State(*(jnp.asarray(a[-1, col:col+1]) for a in ref))
h = jnp.asarray(depths[col:col+1])
stop_frame = args.until * 5 // 4
for begin in range(len(times)-1, stop_frame, 125):
    end = min(begin+125, stop_frame)
    grid = jnp.asarray(np.arange(begin, end+1, dtype=np.float64) * 0.8)
    state, flags = m6(state, h, grid)
    hit = np.flatnonzero(np.asarray(flags))
    if hit.size:
        t = (begin*80 + 1 + int(hit[0])) / 100
        result[21].update(m6_nan_t=t, m6_finite_through=round(t-0.01, 2))
        print(f"case 21 M6 first NaN at t={t:.2f}", flush=True)
    else:
        result[21]["m6_finite_through"] = end * 0.8
        print(f"case 21 M6: no NaN through t={end*0.8:g}", flush=True)
    save()
    if hit.size:
        break
