"""Additional T=200 steepness cases, 256 M6 references on each side per family."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from steepness_panel import OUT, classical, model, reference
import jax.numpy as jnp
import numpy as np

from solver.gen_data.benjamin_feir_sampling import (
    BENJAMIN_FEIR_PARAMETER_GROUPS, BenjaminFeirSample, carrier_steepness_bounds,
)
from solver.gen_data.pipeline.dno_target import project_fixed_band
from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS
from solver.gen_data.stokes_batch_generator import _construct_stokes_batch
from solver.gen_data.tanaka_sampling import TanakaCrest, TanakaSample
from solver.gen_data.trajectory_family_adapters import (
    construct_benjamin_feir_trajectory_batch, construct_tanaka_trajectory_batch,
)
from solver.solvers.dno_series_jax import build_grid

PANEL = OUT / "ood512"
LEVELS = {
    "stokes": [.0175, .020, .0225, .025, .2575, .265, .2725, .28],
    "benjamin_feir": [.035, .040, .045, .0475],
    "benjamin_feir_wide": [.135, .140, .145, .150],
    "tanaka": [.06, .07, .08, .09, .465, .48, .495, .51],
}


def prepare(name: str, out: Path, group: np.ndarray, level: np.ndarray, draw: int) -> None:
    """Draw one set of nuisance parameters per group, reused across its levels."""
    rng = np.random.default_rng([2026121801, list(LEVELS).index(name), draw])
    count = int(group.max()) + 1
    phase = rng.uniform(0, 2 * np.pi, count)[group]
    if name == "stokes":
        # Both branches respect the amplitude bounds even at the most extreme levels.
        x, k = build_grid(1024, 2 * np.pi)
        eta, xi = np.empty((2, len(level), 1024))
        h = np.empty(len(level))
        for branch, modes in enumerate(((10, 13, 16, 19), (14, 16, 18, 20))):
            idx = group % 2 == branch
            if not idx.any():
                continue
            carrier = np.array(modes)[group[idx] // 2 % 4]
            low, high = (1.8, 3.0) if branch else (4., 50.)
            depth = np.exp(rng.uniform(np.log(low), np.log(high), count))[group[idx]]
            h[idx] = depth / carrier if branch else depth
            e, q = _construct_stokes_batch(
                jnp.asarray(x), jnp.asarray(phase[idx]), jnp.asarray(carrier, dtype=jnp.int32),
                jnp.asarray(level[idx] / carrier), 2 * np.pi, jnp.asarray(h[idx]), 1., branch)
            eta[idx] = project_fixed_band(e, k, maximum_wavenumber=128)
            xi[idx] = project_fixed_band(q, k, maximum_wavenumber=128)
    elif name == "tanaka":
        depth = np.exp(rng.uniform(np.log(.20), np.log(.30), count))[group]
        samples = tuple(TanakaSample(float(h0), (TanakaCrest(float(a), float(p), int(d)),))
                        for h0, a, p, d in zip(depth, level, phase, 1 - 2 * (group % 2), strict=True))
        batches = (construct_tanaka_trajectory_batch(samples[i:i+64], PAPER_ROLLOUT_NUMERICS["tanaka"])
                   for i in range(0, len(samples), 64))
        eta, xi, h = (np.concatenate(rows) for rows in zip(*batches, strict=True))
    else:
        d = 2 + group % 4 if name.endswith("_wide") else np.ones_like(group)
        n = 3 * d if name.endswith("_wide") else 12 + group % 8
        ratio = rng.uniform(.05, .10, count)[group]
        waves = tuple(BenjaminFeirSample(int(k0), int(j), float(a), float(r), float(p))
                      for k0, j, a, r, p in zip(n, d, level, ratio, phase, strict=True))
        eta, xi, h = construct_benjamin_feir_trajectory_batch(waves, PAPER_ROLLOUT_NUMERICS["benjamin_feir"])
    if not (np.isfinite(eta).all() and np.isfinite(xi).all() and np.all(np.min(eta, axis=1) > -h)):
        raise ValueError(f"Invalid initial state in {name}")
    np.savez(out / f"{name}.npz", eta=eta, xi=xi, depths=h, level=level, group=group)
    print(f"{name} prepared {len(level)} waves", flush=True)


def replenish(name: str) -> None:
    """Fill only gaps in M6 coverage, taking the first passing draws within each level."""
    sea = name == "jonswap_tma"
    levels = np.array([2, 3, 6, 7] if sea else LEVELS[name])
    target = 128 if sea else 64
    needed = np.full(len(levels), target)
    accepted = np.zeros_like(needed)
    attempts = np.zeros_like(needed)
    extra = PANEL / "extra"
    extra.mkdir(exist_ok=True)
    parts = []
    folder = PANEL
    draw = 0
    while True:
        with np.load(folder / f"{name}.npz") as data, np.load(folder / f"{name}_M6_0.npz") as a, \
                np.load(folder / f"{name}_M6_1.npz") as b:
            cases = dict(data)
            cases.update({key: np.concatenate((a[key], b[key])) for key in ("terminal", "drift", "valid")})
        bins = (cases["level"] * 100).astype(int) if sea else cases["level"]
        take = []
        for i, level in enumerate(levels):
            same = bins == level
            passed = np.flatnonzero(same & cases["valid"])
            attempts[i] += same.sum()
            accepted[i] += len(passed)
            keep = passed[:needed[i]]
            needed[i] -= len(keep)
            take.extend(keep)
        if draw and take:
            parts.append({key: field[take] for key, field in cases.items()})
        print(f"{name} M6 draw {draw}, passed {accepted}/{attempts}, remaining {needed}", flush=True)
        if not needed.any():
            break

        draw += 1
        folder = PANEL / f"draw{draw}"
        folder.mkdir(exist_ok=True)
        # Estimate the next batch from the observed acceptance rate, with a small reserve.
        sizes = np.where(needed > 0, np.ceil((needed + 3) * attempts / np.maximum(accepted, 1)), 0).astype(int)
        if sea:
            from steepness_seas import prepare_seas
            prepare_seas(folder, per_bin=int(sizes.max()), seed=20261218 + draw)
        else:
            rng = np.random.default_rng([2026121802, draw])
            prepare(name, folder, rng.permutation(sizes.sum()), np.repeat(levels, sizes), draw)

        # Generate profiles on CUDA, but apply the original CPU M6 test to every new draw.
        workers = [subprocess.Popen(
            [sys.executable, __file__, "reference", name, "--worker", str(worker), "--out", str(folder)],
            env=dict(os.environ, JAX_PLATFORMS="cpu", XLA_FLAGS="--xla_cpu_multi_thread_eigen=false"),
        ) for worker in (0, 1)]
        if any([p.wait() for p in workers]):
            raise RuntimeError(f"Failed to compute {name} M6 references in {folder}")
    if parts:
        np.savez(extra / f"{name}.npz", allow_pickle=False,
                 **{key: np.concatenate([p[key] for p in parts]) for key in parts[0]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "controls", "reference", "replenish", "classical", "model"])
    parser.add_argument("families", nargs="+", choices=[*LEVELS, "jonswap_tma"])
    parser.add_argument("--worker", type=int, choices=[0, 1])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        args.out = OUT / "controls" if args.stage == "controls" else PANEL
    args.out.mkdir(parents=True, exist_ok=True)
    if args.stage == "prepare":
        for family in args.families:
            if family == "jonswap_tma":
                from steepness_seas import prepare_seas
                prepare_seas(args.out)
            else:
                levels = LEVELS[family]
                prepare(family, args.out, np.repeat(np.arange(64), len(levels)), np.tile(levels, 64), 0)
    elif args.stage == "controls":
        if args.families != ["benjamin_feir"]:
            parser.error("controls requires benjamin_feir")
        # Balance all admissible mode pairs at every measured in-range steepness.
        rng = np.random.default_rng(2026121803)
        bounds = {pair: carrier_steepness_bounds(*pair) for pair in BENJAMIN_FEIR_PARAMETER_GROUPS.values()}
        controls = []
        for step in range(11, 27):
            level = step / 200
            pairs = [pair for pair, (lo, hi) in bounds.items() if lo < level <= hi]
            for n, d in rng.permutation(pairs)[np.arange(32) % len(pairs)]:
                controls.append(BenjaminFeirSample(int(n), int(d), level, rng.uniform(.05, .10), rng.uniform(0, 2*np.pi)))
        eta, xi, h = construct_benjamin_feir_trajectory_batch(tuple(controls), PAPER_ROLLOUT_NUMERICS["benjamin_feir"])
        np.savez(args.out / "benjamin_feir.npz", eta=eta, xi=xi, depths=h,
                 level=[w.carrier_steepness for w in controls],
                 group=[f"{w.carrier_mode}_{w.sideband_offset}" for w in controls])
    elif args.stage == "reference":
        if args.worker is None:
            parser.error("reference requires --worker 0 or 1")
        reference(args.families, args.worker, out=args.out)
    elif args.stage == "replenish":
        for family in args.families:
            replenish(family)
    elif args.stage == "model":
        model(args.families, out=args.out)
    else:
        for order in (3, 2, 4):
            classical(args.families, order, out=args.out)
