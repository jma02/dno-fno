"""First accepted-state NaNs for M1-M5 on the 12 Stokes/Tanaka cases whose epoch-10 NN failed.

Use CUDA_VISIBLE_DEVICES to select a GPU. Match the M6 FP64 pad-8 reference, integrating from
frame zero through T=2000 (not stopping on the energy-drift gate). Each order checkpoints every
100 time units; rerunning the command continues any unfinished orders.
"""
import json
import os
import sys
import time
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

from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
PANEL = ROOT / "outputs/test_panel_s004_32_T1000"
OUT = PANEL / "classical_nan_T2000"
FAMILIES = ("stokes", "tanaka")
SUBSTEPS = 80
END = 2500  # saved intervals, each 0.8 time units
BLOCK = 125


@partial(jax.jit, static_argnames=("order",))
def advance(state: ti.State, depths: jax.Array, grid: jax.Array, order: int) -> tuple[ti.State, jax.Array]:
    params = ti.make_solver_params(1024, 2*np.pi, depths[:, None], dno_order=order, pad_factor=8, filter_fraction=0.25)

    def interval(state: ti.State, data: tuple[jax.Array, jax.Array]) -> tuple[ti.State, jax.Array]:
        t, dt = data

        def step(state: ti.State, i: jax.Array) -> tuple[ti.State, jax.Array]:
            state = ti.project_zero_mean_xi(ti.gauss_legendre_2_if_step(state, t + i*dt, dt, params, iterations=4))
            return state, jnp.isnan(state.eta).any(-1) | jnp.isnan(state.xi).any(-1)

        return jax.lax.scan(step, state, jnp.arange(SUBSTEPS))

    return jax.lax.scan(interval, state, (grid[:-1], jnp.diff(grid) / SUBSTEPS))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    stability = json.loads((PANEL / "model_stability.json").read_text())["families"]
    cases, states, depths = [], [], []
    for family in FAMILIES:
        failures = [f for f in stability[family]["failures"] if f["reason"] == "nonfinite"]
        indices = [f["index"] for f in failures]
        with np.load(ROOT / f"outputs/test_panel_s004_32_T200/{family}_trajs.npz") as z:
            np.testing.assert_array_equal(z["simulation_ids"][indices], [f["simulation_id"] for f in failures])
            states.append([z[name][0, indices] for name in ("truth_eta", "truth_xi")])
            depths.extend(z["depths"][indices])
        cases.extend(dict(family=family, index=f["index"], simulation_id=f["simulation_id"]) for f in failures)
    h = jnp.asarray(depths)
    initial = ti.project_zero_mean_xi(ti.State(*(jnp.asarray(np.concatenate(a)) for a in zip(*states, strict=True))))
    for begin in range(0, END, BLOCK):
        end = begin + BLOCK
        grid = jnp.asarray(np.arange(begin, end+1, dtype=np.float64) * 0.8)
        for order in range(1, 6):
            tic = time.monotonic()
            path = OUT / f"M{order}.npz"
            state = initial
            hits = np.zeros(len(cases), dtype=np.int64)  # zero means no NaN observed
            if path.exists():
                with np.load(path) as z:
                    done = int(z["completed_frame"])
                    hits = z["first_nan_step"]
                    if done >= end or hits.all():
                        continue
                    assert done == begin
                    state = ti.State(jnp.asarray(z["eta"]), jnp.asarray(z["xi"]))
            if begin == 0:
                # A detector must not change the accepted solution. Check a saved interval against the stock solver.
                params = ti.make_solver_params(1024, 2*np.pi, h[:, None], dno_order=order, pad_factor=8, filter_fraction=0.25)
                stock = ti.rollout(ti.State(*(jnp.asarray(np.concatenate(a)) for a in zip(*states, strict=True))),
                                   grid[:2], params, save_gxi=False, substeps_per_interval=SUBSTEPS, method="gl2_if",
                                   implicit_iterations=4, zero_mean_xi=True)
                replay, _ = advance(state, h, grid[:2], order)
                for a, name in zip(replay, ("eta", "xi"), strict=True):
                    np.testing.assert_allclose(a, stock[name][-1], rtol=1e-9, atol=1e-11)
            state, flags = advance(state, h, grid, order)
            flags = np.asarray(flags).reshape(-1, len(cases))
            new = (hits == 0) & flags.any(0)
            hits[new] = begin*SUBSTEPS + 1 + flags[:, new].argmax(0)
            np.testing.assert_array_equal(flags[-1], hits != 0)
            temp = path.with_suffix(".tmp.npz")
            np.savez(temp, eta=np.asarray(state.eta), xi=np.asarray(state.xi),
                     first_nan_step=hits, completed_frame=end)
            temp.replace(path)
            record = dict(order=order, checked_through_t=end*0.8, horizon=2000, step_dt=0.01,
                          cases=[dict(**c, first_nan_t=int(n)/100 if n else None)
                                 for c, n in zip(cases, hits, strict=True)])
            report = path.with_suffix(".json")
            tmp = report.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
            tmp.replace(report)
            print(f"M{order} through t={end*0.8:g}: {np.count_nonzero(hits)}/{len(cases)} NaNs; "
                  f"new {[(cases[k]['family'], cases[k]['index'], int(hits[k])/100) for k in np.flatnonzero(new)]}; "
                  f"{time.monotonic()-tic:.1f}s", flush=True)
