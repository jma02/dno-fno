"""Draw new out-of-range JONSWAP/TMA initial conditions for the T=200 panel."""

import argparse
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.gen_data.jonswap_tma import ResolvedBand, finite_depth_angular_frequency  # noqa: E402
from solver.gen_data.jonswap_tma_sampling import (  # noqa: E402
    JONSWAP_TMA_PARAMETER_GROUPS, JonswapTmaSample, sample_jonswap_tma_at_slope,
)
from solver.gen_data.pipeline.dno_target import project_fixed_band  # noqa: E402
from solver.gen_data.pipeline.time_selection import floor_saved_time_grid  # noqa: E402
from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS  # noqa: E402
from solver.gen_data.pipeline.trajectory_integration import resample_to_target_grid  # noqa: E402
from solver.gen_data.pipeline.trajectory_rollout import execute_adjustment_batch, execute_trajectory_batch  # noqa: E402
from solver.gen_data.trajectory_family_adapters import construct_jonswap_tma_trajectory_batch  # noqa: E402
from solver.solvers.dno_series_jax import build_grid  # noqa: E402

jax.config.update("jax_enable_x64", True)
CONFIG = PAPER_ROLLOUT_NUMERICS["jonswap_tma"]
BAND = ResolvedBand(CONFIG.length, CONFIG.target_maximum_wavenumber)


def screen(samples: tuple[JonswapTmaSample, ...], periods: np.ndarray) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Return the adjusted endpoints whose 16-period production runs pass."""
    initial, valid = construct_jonswap_tma_trajectory_batch(samples, CONFIG, band=BAND)
    if initial is None:
        raise RuntimeError("No finite positive-depth JONSWAP/TMA initial states in batch")
    periods = periods[list(valid)]
    adjusted = execute_adjustment_batch(
        initial.eta0, initial.xi0, initial.depths,
        tuple(floor_saved_time_grid(20 * period, saved_dt=CONFIG.saved_dt) for period in periods),
        nonlinear_ramp_times=10 * periods, nonlinear_ramp_order=4, config=CONFIG)
    endpoints = [(i, state) for i, state in enumerate(adjusted) if state is not None]
    if not endpoints:
        return {}
    indices = [i for i, _ in endpoints]
    production = execute_trajectory_batch(
        np.stack([e for _, (e, _) in endpoints]), np.stack([x for _, (_, x) in endpoints]),
        initial.depths[indices],
        tuple(floor_saved_time_grid(16 * periods[i], saved_dt=CONFIG.saved_dt) for i in indices),
        config=CONFIG)
    return {valid[i]: state for (i, state), result in zip(endpoints, production, strict=True) if result is not None}


def prepare_seas(out: Path, *, per_bin: int = 128, seed: int = 20261218) -> None:
    """Keep the first qualifying seas in each bin, in draw order across all 27 groups."""
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    groups = list(JONSWAP_TMA_PARAMETER_GROUPS)
    streams = {edge: np.random.default_rng([seed, edge]) for edge in (2, 3, 6, 7)}
    kept = {edge: [] for edge in streams}
    while any(len(rows) < per_bin for rows in kept.values()):
        draws = []
        for edge, rng in streams.items():
            remaining = per_bin - len(kept[edge])
            if not remaining:
                continue
            size = min(128, max(16, 2 * remaining))
            names = [str(group) for _ in range((size + len(groups) - 1) // len(groups))
                     for group in rng.permutation(groups)][:size]
            levels = rng.uniform(edge / 100, (edge + 1) / 100, size)
            draws.extend((edge, name, level, sample_jonswap_tma_at_slope(name, level, rng=rng, band=BAND))
                         for name, level in zip(names, levels, strict=True))

        # Batch similar periods for speed, then restore draw order before applying each quota.
        periods = np.array([2 * np.pi / finite_depth_angular_frequency(
            np.array([s.parameters.peak_wavenumber]), depth=s.parameters.depth, gravity=CONFIG.gravity)[0]
            for _, _, _, s in draws])
        order = np.argsort(periods)
        accepted = {}
        for start_idx in range(0, len(order), 128):
            idx = order[start_idx:start_idx+128]
            batch = screen(tuple(draws[i][3] for i in idx), periods[idx])
            accepted.update({idx[j]: state for j, state in batch.items()})
            print(f"screened {start_idx+len(idx)}/{len(order)} in {time.monotonic()-start:.1f}s", flush=True)
        for edge, rows in kept.items():
            ids = [i for i, record in enumerate(draws) if record[0] == edge]
            if not ids:
                continue
            passed = [i for i in ids if i in accepted]
            rows.extend((*accepted[i], draws[i][3].parameters.depth, draws[i][2], draws[i][1])
                        for i in passed[:per_bin-len(rows)])
            print(f"s in [{edge/100:.2f}, {(edge+1)/100:.2f}) batch accepted {len(passed)}/{len(ids)}, "
                  f"kept {len(rows)}/{per_bin}", flush=True)

    eta, xi, depths, levels, names = map(np.stack, zip(*(row for rows in kept.values() for row in rows), strict=True))
    _, k = build_grid(CONFIG.target_nx, CONFIG.length)
    e, x = (project_fixed_band(resample_to_target_grid(jnp.asarray(field), config=CONFIG), k,
                               maximum_wavenumber=BAND.maximum_wavenumber) for field in (eta, xi))
    np.savez(out / "jonswap_tma.npz", eta=e, xi=x, depths=depths, level=levels, group=names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-bin", type=int, default=128)
    parser.add_argument("--seed", type=int, default=20261218)
    args = parser.parse_args()
    prepare_seas(args.output, per_bin=args.per_bin, seed=args.seed)
