"""Controlled steepness sweeps for the four wave families at T=200."""

import argparse
from functools import partial
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
RUN = ROOT / "outputs/fb384_projected/epoch10/activation_precision"
OUT = RUN / "steepness_T200"
TIMES = np.arange(251) * 0.8
FAMILIES = ["stokes", "benjamin_feir", "tanaka", "benjamin_feir_wide", "jonswap_tma"]


def prepare_waves() -> None:
    """Keep each wave's other parameters fixed as steepness varies."""
    from solver.gen_data.benjamin_feir_sampling import BenjaminFeirSample
    from solver.gen_data.pipeline.dno_target import project_fixed_band
    from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS
    from solver.gen_data.stokes_batch_generator import _construct_stokes_batch
    from solver.gen_data.tanaka_sampling import TanakaCrest, TanakaSample
    from solver.gen_data.trajectory_family_adapters import (
        construct_benjamin_feir_trajectory_batch, construct_tanaka_trajectory_batch,
    )
    from solver.solvers.dno_series_jax import build_grid

    rng = np.random.default_rng(20261218)
    phase = rng.uniform(0, 2 * np.pi, 8)
    levels = np.array([.02, .03, .08, .15, .20, .25, .265, .28])
    x, k = build_grid(1024, 2 * np.pi)
    states = []
    for branch, modes in enumerate(((10, 13, 16, 19), (14, 16, 18, 20))):
        carrier = np.repeat(modes, len(levels))
        depths = 2.0 / carrier if branch else np.full(len(carrier), 10.0)
        eta, xi = _construct_stokes_batch(
            jnp.asarray(x), jnp.repeat(jnp.asarray(phase[4*branch:4*branch+4]), len(levels)),
            jnp.asarray(carrier, dtype=jnp.int32), jnp.asarray(np.tile(levels, 4) / carrier),
            2 * np.pi, jnp.asarray(depths), 1.0, branch)
        states.append((project_fixed_band(eta, k, maximum_wavenumber=128),
                       project_fixed_band(xi, k, maximum_wavenumber=128), depths))
    e, x0, h = (np.concatenate(a) for a in zip(*states, strict=True))
    np.savez(OUT / "stokes.npz", eta=e, xi=x0, depths=h,
             level=np.tile(levels, 8), group=np.repeat(np.arange(8), len(levels)))

    ratios = rng.uniform(.05, .10, 8)
    # Narrow sidebands admit the low end of the training range, wider ones the high end.
    for name, modes, levels in (
        ("benjamin_feir", [(12+i, 1) for i in range(8)], np.array([.035, .045, .06, .08, .105, .125, .14, .15])),
        ("benjamin_feir_wide", [(3*j, j) for j in (2, 3, 4, 5)] * 2, np.array([.125, .13, .135, .14, .15])),
    ):
        bf = tuple(BenjaminFeirSample(n, d, float(level), float(ratios[i]), float(phase[i]))
                   for i, (n, d) in enumerate(modes) for level in levels)
        e, x0, h = construct_benjamin_feir_trajectory_batch(bf, PAPER_ROLLOUT_NUMERICS["benjamin_feir"])
        np.savez(OUT / f"{name}.npz", eta=e, xi=x0, depths=h,
                 level=np.tile(levels, 8), group=np.repeat(np.arange(8), len(levels)))

    levels = np.array([.06, .08, .10, .20, .35, .45, .48, .51])
    crests = tuple(TanakaSample(float(h), (TanakaCrest(float(level), float(phase[i]), (-1)**i),))
                   for i, h in enumerate(np.linspace(.20, .30, 8)) for level in levels)
    e, x0, h = construct_tanaka_trajectory_batch(crests, PAPER_ROLLOUT_NUMERICS["tanaka"])
    np.savez(OUT / "tanaka.npz", eta=e, xi=x0, depths=h,
             level=np.tile(levels, 8), group=np.repeat(np.arange(8), len(levels)))


def prepare_seas() -> None:
    """Pool both propagation directions across all 27 slope-pilot groups."""
    chunks = []
    for suffix in ("20261114_b", "steep_20261114"):
        path = ROOT / f"outputs/jonswap_slope_pilot_{suffix}/jonswap_tma_trajs.npz"
        with np.load(path) as data:
            np.testing.assert_allclose(data["times"], TIMES)
            e, x, h = data["truth_eta"], data["truth_xi"], data["depths"]
            drift = data["truth_energy_drift"]
            valid = (np.isfinite(e).all((0, 2)) & np.isfinite(x).all((0, 2))
                     & (e.min((0, 2)) > -h) & (drift <= 1e-3))
            chunks.append(dict(eta=e[0].copy(), xi=x[0].copy(), depths=h, level=data["slope"],
                               group=data["group"], terminal=e[-1].copy(), drift=drift, valid=valid))
    np.savez(OUT / "jonswap_tma.npz", allow_pickle=False, **{k: np.concatenate([c[k] for c in chunks]) for k in chunks[0]})


def reference(families: list[str], worker: int, *, out: Path = OUT) -> None:
    """One CPU socket per half-panel. Save the terminal M6 state and peak drift."""
    from concurrent.futures import ThreadPoolExecutor
    from solver.solvers.dno_series_jax import dno_series_eval

    @jax.jit
    def solve(e: jax.Array, x: jax.Array, h: jax.Array) -> tuple[jax.Array, ...]:
        params = ti.make_solver_params(1024, 2 * np.pi, h[:, None], dno_order=6, pad_factor=2, filter_fraction=0.25)
        fields = ti.rollout(ti.State(e[None], x[None]), jnp.asarray(TIMES), params, save_gxi=False,
                            substeps_per_interval=80, method="gl2_if", implicit_iterations=4, zero_mean_xi=True)
        eta, xi = fields["eta"], fields["xi"]
        q = dno_series_eval(eta, xi, params.k, params.depth, 6, pad_factor=8)
        energy = (np.pi / 1024) * jnp.sum(eta**2 + xi * ti.apply_lowpass(q, params.k, 0.25), axis=-1)
        drift = jnp.max(jnp.abs(energy - energy[0]) / (jnp.abs(energy[0]) + 1e-12))
        valid = jnp.isfinite(eta).all() & jnp.isfinite(xi).all() & (eta.min() > -h[0]) & (drift <= 1e-3)
        return eta[-1, 0], drift, valid

    with ThreadPoolExecutor(max_workers=32) as pool:
        for family in families:
            with np.load(out / f"{family}.npz") as data:
                e, x, h = (np.array_split(data[k], 2)[worker] for k in ("eta", "xi", "depths"))
            start = time.monotonic()
            print(f"{family} M6 starting {len(h)} cases", flush=True)
            results = pool.map(lambda a, b, d: jax.block_until_ready(solve(a, b, d)), e, x, h[:, None])
            terminal = np.empty_like(e)
            drift, valid = np.empty(len(h)), np.empty(len(h), dtype=bool)
            for i, result in enumerate(results):
                terminal[i], drift[i], valid[i] = result
                if (i + 1) % 32 == 0 and i + 1 < len(h):
                    print(f"{family} M6 {i+1}/{len(h)} in {time.monotonic()-start:.1f}s", flush=True)
            np.savez(out / f"{family}_M6_{worker}.npz", terminal=terminal, drift=drift, valid=valid)
            print(f"{family} M6 {valid.sum()}/{len(h)} in {time.monotonic()-start:.1f}s", flush=True)


def classical(families: list[str], order: int, *, out: Path = OUT) -> None:
    """Use the paper's lagged CUDA solver with ten saved intervals per launch."""
    from scripts.classical_batched import batched_rollout

    solve = jax.jit(partial(batched_rollout, substeps=80, order=order, filter_fraction=0.25, lagged=True))
    cases = []
    for family in families:
        with np.load(out / f"{family}.npz") as data:
            cases.append((data["eta"], data["xi"], data["depths"]))
    e, x, h = (jnp.asarray(np.concatenate(a)) for a in zip(*cases, strict=True))
    valid = jnp.ones(len(h), dtype=bool)
    start = time.monotonic()
    for offset in range(0, 250, 10):
        eta, xi = solve(e, x, h, jnp.asarray(TIMES[offset:offset+11]))
        valid &= jnp.isfinite(eta).all((0, 2)) & jnp.isfinite(xi).all((0, 2)) & (eta.min((0, 2)) > -h)
        e, x = eta[-1], xi[-1]
        if offset % 50 == 0 or offset == 240:
            print(f"M{order} t={TIMES[offset+10]:g} {int(valid.sum())}/{len(h)} in {time.monotonic()-start:.1f}s",
                  flush=True)
    ends = np.cumsum([len(case[2]) for case in cases])
    for family, terminal, ok in zip(families, np.split(np.asarray(e), ends[:-1]),
                                    np.split(np.asarray(valid), ends[:-1]), strict=True):
        np.savez(out / f"{family}_M{order}.npz", terminal=terminal, valid=ok)


def model(families: list[str], *, out: Path = OUT) -> None:
    from scripts.benchmark_classical import classical_hat
    from scripts.classical_optimized import hero_network, optimized_rollout, pad_trunk
    from solver.evals.model_rollout import load_run

    hero = pad_trunk(load_run(RUN, checkpoint="weight_ema"))
    print(f"Projected EMA epoch {hero.epoch}", flush=True)

    @jax.jit
    def predict(state: ti.State, depth: jax.Array) -> tuple[jax.Array, jax.Array]:
        params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=1,
                                       pad_factor=1, filter_fraction=0.25)
        saved = partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024,
                        order=1, pad_factor=1, backend="interleaved_cufftdx", precision="fp64")
        fields = optimized_rollout(state, jnp.asarray(TIMES), params=params, substeps=80,
                                   predict_hat=saved, network=hero_network(hero, jnp.log(depth)), nnet=64)
        return fields["eta"][:, 0], fields["xi"][:, 0]

    for family in families:
        with np.load(out / f"{family}.npz") as data:
            e, x, h = data["eta"], data["xi"], data["depths"]
        valid = np.empty(len(h), dtype=bool)
        terminal = np.empty_like(e)
        start = time.monotonic()
        for i in range(len(h)):
            state = ti.State(jnp.asarray(e[i:i+1]), jnp.asarray(x[i:i+1]))
            eta, xi = map(np.asarray, predict(state, jnp.asarray(h[i:i+1])))
            valid[i] = np.isfinite(eta).all() and np.isfinite(xi).all() and eta.min() > -h[i]
            terminal[i] = eta[-1]
            if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(h):
                print(f"{family} EMA {i+1}/{len(h)} in {time.monotonic()-start:.1f}s", flush=True)
        np.savez(out / f"{family}_ema.npz", terminal=terminal, valid=valid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("seas", help="Collect JONSWAP/TMA slopes and M6 reference states")
    commands.add_parser("waves", help="Construct Stokes, Benjamin–Feir and Tanaka waves")
    commands.add_parser("reference", help="Compute half the M6 reference cases on CPU").add_argument(
        "--worker", type=int, choices=(0, 1), required=True)
    commands.add_parser("classical", help="Score a Craig–Sulem order on CUDA").add_argument(
        "--order", type=int, choices=(2, 3, 4), required=True)
    commands.add_parser("model", help="Score the projected EMA on CUDA").add_argument(
        "families", nargs="+", choices=FAMILIES)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage == "waves":
        prepare_waves()
    elif args.stage == "seas":
        prepare_seas()
    elif args.stage == "reference":
        reference(FAMILIES[:-1], args.worker)
    elif args.stage == "classical":
        classical(FAMILIES, args.order)
    elif args.stage == "model":
        model(args.families)
