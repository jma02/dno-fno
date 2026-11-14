"""Where can the JONSWAP/TMA family go past peak steepness 0.08? Dataset rejection rate by steepness bin.

Draws seas with the dataset's sampling law (scripts/generate_paper_dataset.py, solver/gen_data/jonswap_tma_sampling.py)
conditioned on k_p H_s / 2 falling in each bin, for every one of the 27 parameter groups, and runs them through the
dataset's own adjustment (Dommermuth, 20 T_p) and production run (16 T_p) with its rejection rules. Records the stage
that rejected each sea, the production run's largest Hamiltonian drift, and the share of energy the restriction to
|k| <= 128 removes (one minus the restricted M6 energy over the solver-grid M4 energy, largest over saved frames).
--ramp-periods and --burn-periods change the adjustment, to test whether a gentler start rescues steep seas.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/jonswap_steep_regime_survey.py --per-group 2 --seed 1 \
        --output outputs/jonswap_steep_regime_survey_20261112/seed1
"""
import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import numpy as np  # noqa: E402

from solver.gen_data.jonswap_tma import (  # noqa: E402
    PAPER_RELATIVE_FREQUENCY_MAXIMUM, PAPER_SHALLOW_PEAK_MODES, JonswapTmaParameters, ResolvedBand,
    finite_depth_angular_frequency, positive_mode_wavenumbers,
)
from solver.gen_data.jonswap_tma_sampling import (  # noqa: E402
    DEEP_DEPTH_BOUNDS, FINITE_DEPTH_BOUNDS, JONSWAP_TMA_PARAMETER_GROUPS, PEAK_WAVENUMBER_BOUNDS,
    SHALLOW_DEPTH_WAVENUMBER_BOUNDS, JonswapTmaSample,
)
from solver.gen_data.pipeline import trajectory_rollout  # noqa: E402
from solver.gen_data.pipeline.time_selection import floor_saved_time_grid  # noqa: E402
from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS  # noqa: E402
from solver.gen_data.trajectory_family_adapters import construct_jonswap_tma_trajectory_batch  # noqa: E402

jax.config.update("jax_enable_x64", True)
# The 2026-11-12 survey draws the dataset's former H_s law with the k_p H_s / 2 cap raised.
SIGNIFICANT_HEIGHT_BOUNDS = (0.005, 0.03)
SHALLOW_RELATIVE_HEIGHT_BOUNDS = (0.03, 0.16)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--edges", type=float, nargs="+", default=[0.06, 0.08, 0.09, 0.10, 0.11, 0.12, 0.14])
parser.add_argument("--per-group", type=int, default=2, help="Seas per parameter group and steepness bin.")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--ramp-periods", type=float, default=10.0)
parser.add_argument("--burn-periods", type=float, default=20.0)
parser.add_argument("--solver-batch", type=int, default=32)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
numerics = PAPER_ROLLOUT_NUMERICS["jonswap_tma"]
band = ResolvedBand(numerics.length, numerics.target_maximum_wavenumber)
modes = positive_mode_wavenumbers(band=band).size
rng = np.random.default_rng(args.seed)

samples, groups, bins = [], [], []
for group, (regime, gamma, right) in JONSWAP_TMA_PARAMETER_GROUPS.items():
    for b, (low, high) in enumerate(zip(args.edges[:-1], args.edges[1:])):
        for _ in range(args.per_group):
            peak = 2.0 * np.pi * int(rng.choice(PAPER_SHALLOW_PEAK_MODES)) / band.length if regime == "shallow" else 0.0
            while True:  # the dataset sampler's law, with the steepness cap replaced by the bin
                if regime == "shallow":
                    depth_wavenumber = float(rng.uniform(*SHALLOW_DEPTH_WAVENUMBER_BOUNDS))
                    relative_height = float(rng.uniform(*SHALLOW_RELATIVE_HEIGHT_BOUNDS))
                    depth = depth_wavenumber / peak
                    height, steepness = 2.0 * depth * relative_height, depth_wavenumber * relative_height
                else:
                    depth = float(rng.uniform(*(FINITE_DEPTH_BOUNDS if regime == "finite" else DEEP_DEPTH_BOUNDS)))
                    height, peak = float(rng.uniform(*SIGNIFICANT_HEIGHT_BOUNDS)), float(rng.uniform(*PEAK_WAVENUMBER_BOUNDS))
                    steepness = peak * height / 2.0
                frequencies = finite_depth_angular_frequency(np.asarray([peak, band.maximum_wavenumber]), depth=depth,
                                                             gravity=1.0)
                if low < steepness <= high and frequencies[1] >= PAPER_RELATIVE_FREQUENCY_MAXIMUM * frequencies[0]:
                    break
            samples.append(JonswapTmaSample(JonswapTmaParameters(
                depth=depth, significant_height=height, peak_wavenumber=peak, peak_enhancement=gamma,
                right_moving_fraction=right),
                                            rng.uniform(0.0, 2.0 * np.pi, modes), rng.uniform(0.0, 2.0 * np.pi, modes)))
            groups.append(group)
            bins.append(b)

initial, valid = construct_jonswap_tma_trajectory_batch(tuple(samples), numerics, band=band)
assert initial is not None, "no sea survived construction"
periods = np.asarray([2.0 * math.pi / float(finite_depth_angular_frequency(
    np.asarray([s.parameters.peak_wavenumber]), depth=s.parameters.depth, gravity=1.0)[0]) for s in samples])
stage = np.full(len(samples), "construct", dtype="<U16")  # last stage reached: construct / adjustment / production / accepted
drift, restriction_loss, tail = (np.full(len(samples), np.nan) for _ in range(3))
captured = {}
integrate_batch = trajectory_rollout.integrate_batch
trajectory_rollout.integrate_batch = lambda **kwargs: captured.setdefault("rollout", integrate_batch(**kwargs))
k = np.fft.rfftfreq(numerics.nx, numerics.length / numerics.nx / (2.0 * np.pi))
order = sorted(range(len(valid)), key=lambda position: periods[valid[position]])
for start in range(0, len(order), args.solver_batch):
    positions = order[start:start + args.solver_batch]
    cases = [valid[p] for p in positions]
    stage[cases] = "adjustment"
    endpoints = trajectory_rollout.execute_adjustment_batch(
        initial.eta0[positions], initial.xi0[positions], initial.depths[positions],
        tuple(floor_saved_time_grid(args.burn_periods * periods[c], saved_dt=numerics.saved_dt) for c in cases),
        nonlinear_ramp_times=args.ramp_periods * periods[cases], nonlinear_ramp_order=4, config=numerics)
    kept = [(p, e) for p, e in zip(positions, endpoints, strict=True) if e is not None]
    if not kept:
        continue
    cases = [valid[p] for p, _ in kept]
    stage[cases] = "production"
    depths = initial.depths[[p for p, _ in kept]]
    eta_hat = np.fft.rfft(np.stack([e[0] for _, e in kept]), axis=-1)
    xi_hat = np.fft.rfft(np.stack([e[1] for _, e in kept]), axis=-1)
    quadratic = np.abs(eta_hat) ** 2 + k * np.tanh(k * depths[:, None]) * np.abs(xi_hat) ** 2
    tail[cases] = quadratic[:, k > numerics.target_maximum_wavenumber].sum(-1) / quadratic.sum(-1)
    captured.clear()
    produced = trajectory_rollout.execute_trajectory_batch(
        np.stack([e[0] for _, e in kept]), np.stack([e[1] for _, e in kept]), depths,
        tuple(floor_saved_time_grid(16.0 * periods[c], saved_dt=numerics.saved_dt) for c in cases), config=numerics)
    rollout = captured["rollout"]
    for column, (case, trajectory) in enumerate(zip(cases, produced, strict=True)):
        frames = floor_saved_time_grid(16.0 * periods[case], saved_dt=numerics.saved_dt).size
        internal = rollout.solver_grid_health.hamiltonian[:frames, column]
        with np.errstate(invalid="ignore", divide="ignore"):
            drift[case] = np.max(np.abs(internal - internal[0])) / abs(internal[0])
            restricted = 0.5 * np.sum(rollout.xi[:frames, column] * rollout.gxi[:frames, column]
                                      + rollout.eta[:frames, column] ** 2, axis=-1) * numerics.length / numerics.target_nx
            restriction_loss[case] = np.max(1.0 - restricted / internal)
        if trajectory is not None:
            stage[case] = "accepted"
    print(f"batch {start // args.solver_batch + 1}/{-(-len(order) // args.solver_batch)}: "
          f"accepted {(stage == 'accepted').sum()} so far", flush=True)

parameters = [s.parameters for s in samples]
arrays: dict[str, Any] = {field: np.asarray([getattr(p, field) for p in parameters])
                                 for field in JonswapTmaParameters._fields}
arrays.update(group=np.asarray(groups), steepness_bin=np.asarray(bins), edges=np.asarray(args.edges), stage=stage,
              drift=drift, restriction_loss=restriction_loss, tail_energy_fraction=tail, peak_period=periods,
              regime=np.asarray([JONSWAP_TMA_PARAMETER_GROUPS[g][0] for g in groups]),
              peak_steepness=np.asarray([p.peak_wavenumber * p.significant_height / 2.0 for p in parameters]))
np.savez(args.output / "survey.npz", **arrays)
for b, (low, high) in enumerate(zip(args.edges[:-1], args.edges[1:])):
    members = np.asarray(bins) == b
    print(f"({low:.2f}, {high:.2f}]: accepted {(stage[members] == 'accepted').sum()}/{members.sum()}, rejected at "
          + ", ".join(f"{name} {(stage[members] == name).sum()}" for name in ("construct", "adjustment", "production")))
