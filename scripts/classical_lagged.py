"""Portable JAX implementation of the paper's lagged M1–M5 comparison.

Run python -m scripts.classical_lagged DIR --pack locally. Copy DIR/inputs to
the node and run --worker 0 through --worker 7 in separate processes, each
with one visible GPU. Copy DIR/M*/model back to the long panel directory
and use eval_long_panel.py score --n-ics 1024 --reference-pad 2 --order M.
"""

import argparse
from functools import partial
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import numpy as np

from solver.solvers import time_integrator as ti
from solver.solvers.dno_series_jax import _dno_series_hat


def lagged_rollout(
    eta: jax.Array, xi: jax.Array, depths: jax.Array, times: jax.Array, *,
    substeps: int, order: int,
) -> tuple[jax.Array, jax.Array]:
    """Return both FP64 histories [time, case, x] including the initial state."""
    nx = eta.shape[-1]
    params = ti.make_solver_params(nx, 2 * jnp.pi, depths[:, None], dno_order=order,
                                   pad_factor=1, filter_fraction=0.25)
    modes = nx // 2 + 1
    params = params._replace(k=params.k[:modes], g0=params.g0[:, :modes])
    root = jnp.sqrt(3.0) / 6
    c = jnp.array([0.5 - root, 0.5 + root])[:, None, None]
    weights = jnp.array([[0.25, 0.25 - root], [0.25 + root, 0.25]])[:, :, None, None]

    def interval(
        state: ti.SpectralState, dt: jax.Array,
    ) -> tuple[ti.SpectralState, jax.Array]:
        def rhs(
            stages: ti.SpectralState, previous: jax.Array, iteration: int, last: int,
        ) -> tuple[ti.SpectralState, jax.Array]:
            e, x = ti.apply_linear_flow_hat(stages, c * dt, params)
            terms = _dno_series_hat(e, x, params.k, params.g0, nx=nx, order=last,
                                    pad_factor=1, return_terms=True)
            base = terms[..., 0, :] + terms[..., 1, :]
            total = base
            for m in range(2, last + 1):
                total = total + terms[..., m, :]
            # The first sweep uses its own correction. Later sweeps use the
            # preceding one in both equations and refresh G0 + G1 each time.
            correction = total - base
            velocity = base + jnp.where(iteration == 0, correction, previous)
            fields = jnp.stack((1j * params.k * e, 1j * params.k * x, velocity))
            ex, xx, q = 2 * jnp.fft.irfft(fields, n=2 * nx)
            bernoulli = -0.5 * xx**2 + 0.5 * (q + ex * xx)**2 / (1 + ex**2)
            nonlinear = ti.SpectralState(velocity - terms[..., 0, :],
                                         0.5 * jnp.fft.rfft(bernoulli)[..., :modes])
            return ti.apply_linear_flow_hat(ti._lowpass_hat(nonlinear, params), -c * dt, params), correction

        def step(_: int, v0: ti.SpectralState) -> ti.SpectralState:
            def sweep(
                iteration: int, carry: tuple[ti.SpectralState, jax.Array],
            ) -> tuple[ti.SpectralState, jax.Array]:
                f, correction = rhs(*carry, iteration, order)
                stages = jax.tree.map(
                    lambda v, y: v + dt * (weights[:, 0] * y[0] + weights[:, 1] * y[1]), v0, f,
                )
                return stages, correction

            stages = jax.tree.map(lambda v: jnp.stack((v, v)), v0)
            stages, previous = jax.lax.fori_loop(0, 4, sweep, (stages, jnp.zeros_like(stages.eta_hat)))
            # The last evaluation consumes sweep 3's correction.
            f = rhs(stages, previous, 4, 1)[0]
            v1 = jax.tree.map(lambda v, y: v + (0.5 * dt) * (y[0] + y[1]), v0, f)
            e, x = ti._lowpass_hat(ti.apply_linear_flow_hat(v1, dt, params), params)
            return ti.SpectralState(e.at[..., 0].set(e[..., 0].real), x.at[..., 0].set(0))

        result = jax.lax.fori_loop(0, substeps, step, state)
        return result, jnp.fft.irfft(jnp.stack(result), n=nx)

    initial = jnp.stack(ti.project_zero_mean_xi(ti.State(eta, xi)))
    spectra = jnp.fft.rfft(initial).at[..., -1].set(0)
    _, frames = jax.lax.scan(interval, ti.SpectralState(*spectra), jnp.diff(times) / substeps)
    history = jnp.concatenate((initial[None], frames))
    return history[:, 0], history[:, 1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pack", action="store_true")
    mode.add_argument("--worker", type=int, choices=range(8))
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    families = ("stokes", "tanaka", "benjamin_feir", "jonswap_tma")
    orders = (3, 4, 2, 1, 5)
    times = np.arange(1251) * 0.8
    inputs = args.directory / "inputs"
    if args.pack:
        inputs.mkdir(parents=True, exist_ok=True)
        short = Path("outputs/test_panel_s004_1024_T200")
        run = Path("outputs/fb384_projected/epoch10/activation_precision") / short.name
        for family in families:
            with np.load(short / f"{family}_trajs.npz") as archive, np.load(run / f"{family}_histories.npz") as previous:
                np.testing.assert_array_equal(archive["times"], times[:251])
                np.testing.assert_array_equal(previous["times"], archive["times"])
                eta, xi = archive["truth_eta"], archive["truth_xi"][0].copy()
                ids, depths = archive["simulation_ids"], archive["depths"]
                errors = {f"M{m}": previous[f"{family}_{m}"] for m in orders}
                for start in (0, 512):
                    block = slice(start, start + 512)
                    np.savez(inputs / f"{family}_{start:04d}.npz", truth_eta=eta[:, block], xi=xi[block],
                             depths=depths[block], simulation_ids=ids[block],
                             **{name: values[:, block] for name, values in errors.items()})
                    print(f"Packed {family} cases {start}:{start+512}", flush=True)
        raise SystemExit

    device, = jax.local_devices()
    family = families[args.worker // 2]
    start = 512 * (args.worker % 2)
    with np.load(inputs / f"{family}_{start:04d}.npz") as archive:
        truth, xi0 = archive["truth_eta"], archive["xi"]
        h, ids = archive["depths"], archive["simulation_ids"]
        archived = {m: archive[f"M{m}"] for m in orders}
    label = f"{family} cases {start}:{start + len(ids)}"
    print(label, device.device_kind, flush=True)
    for order in orders:
        dest = args.directory / f"M{order}" / "model"
        dest.mkdir(parents=True, exist_ok=True)
        paths = [dest / f"{family}_{start + i:04d}.npz" for i in range(0, len(ids), 32)]
        if all(path.exists() for path in paths):
            continue
        solve = jax.jit(partial(lagged_rollout, substeps=80, order=order))
        # The scorer needs both fields at the reporting horizons, and the
        # finiteness and water-depth checks at every saved time in between.
        eta = np.empty((len(times[::250]), *xi0.shape), dtype=np.float64)
        xi = np.empty_like(eta)
        valid = np.empty((len(times), len(ids)), dtype=bool)
        prefix = np.empty_like(archived[order])
        e, x = truth[0], xi0
        eta[0], xi[0] = e, x
        valid[0] = np.isfinite(e).all(-1) & np.isfinite(x).all(-1) & (e.min(-1) > -h)
        prefix[0] = 0
        tic = time.monotonic()
        for offset in range(0, len(times) - 1, 10):
            stop = offset + 10
            a, b = jax.device_get(solve(e, x, h, times[offset:stop + 1]))
            e, x = a[-1], b[-1]
            saved = slice(offset + 1, stop + 1)
            valid[saved] = np.isfinite(a[1:]).all(-1) & np.isfinite(b[1:]).all(-1) & (a[1:].min(-1) > -h)
            if stop <= 250:
                with np.errstate(all="ignore"):
                    prefix[saved] = (np.linalg.norm(a[1:] - truth[saved], axis=-1)
                                     / np.linalg.norm(truth[saved], axis=-1))
                if offset == 0:
                    np.testing.assert_allclose(prefix[1], archived[order][1], rtol=0,
                                               atol=1e-10 if order <= 3 else 1e-8, equal_nan=False)
                if stop == 250:
                    prior = archived[order]
                    joint = np.isfinite(prior) & np.isfinite(prefix)
                    gap = np.max(abs(prefix[joint] - prior[joint]))
                    changes = np.count_nonzero(np.isfinite(prior) != np.isfinite(prefix))
                    print(f"{label} M{order} prefix max difference {gap:.3g}, finite-status differences {changes}",
                          flush=True)
            if stop % 250 == 0:
                eta[stop // 250], xi[stop // 250] = e, x
            if stop == 10 or stop % 250 == 0:
                print(f"{label} M{order} t={times[stop]:g} after {time.monotonic() - tic:.1f}s", flush=True)
        for i, path in enumerate(paths):
            cols = slice(32 * i, 32 * (i + 1))
            temp = path.with_suffix(".partial.npz")
            np.savez(temp, simulation_ids=ids[cols], depths=h[cols], times=times[::250],
                     eta=eta[:, cols], xi=xi[:, cols], valid=valid[:, cols], prefix_errors=prefix[:, cols])
            temp.replace(path)
