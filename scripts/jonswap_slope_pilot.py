"""Pilot for a steeper JONSWAP/TMA family: seas drawn by per-direction RMS slope instead of significant height.

The per-direction RMS slope s = (H_s / 4) sqrt(sum_k f_k k^2) sqrt(max(r, 1 - r)) (f_k: the resolved spectrum's energy
fractions, r: right-moving fraction) ranks both rejection (scripts/jonswap_steep_regime_analysis.py) and the
Craig-Sulem error at T = 200 (the 2026-11-12 steepness sweeps) better than k_p H_s / 2. Every one of the 27 parameter
groups draws one sea per slope bin: k_p, h, gamma and r follow the dataset's law, H_s is solved from s, and the draw is
repeated until H_s / (2h) <= 0.16 (the shallow regime's current bound, now applied to every regime) and the band
check of the dataset holds. States are built, adjusted (Dommermuth, 20 T_p), put through the dataset's production run
(16 T_p) with its rejection rules, and restricted to |k| <= 128 on 1024 points as the dataset builds them, then run with
M6 at pad 8 to T = 200 like the panel reference. Writes the archive keys that scripts/eval_classical_panel.py reads,
plus the sea parameters, the slope and truth_energy_drift.

    CUDA_VISIBLE_DEVICES=1 uv run --no-sync scripts/jonswap_slope_pilot.py --output outputs/jonswap_slope_pilot_20261114
"""
import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.eval_suite import FAMILY_CONFIGS  # noqa: E402
from solver.gen_data.jonswap_tma import (  # noqa: E402
    PAPER_RELATIVE_FREQUENCY_MAXIMUM, PAPER_SHALLOW_PEAK_MODES, JonswapTmaParameters, ResolvedBand,
    finite_depth_angular_frequency, jonswap_tma_spectrum, positive_mode_wavenumbers,
)
from solver.gen_data.jonswap_tma_sampling import (  # noqa: E402
    DEEP_DEPTH_BOUNDS, FINITE_DEPTH_BOUNDS, JONSWAP_TMA_PARAMETER_GROUPS, PEAK_WAVENUMBER_BOUNDS,
    SHALLOW_DEPTH_WAVENUMBER_BOUNDS, SHALLOW_RELATIVE_HEIGHT_BOUNDS, JonswapTmaSample,
)
from solver.gen_data.pipeline.dno_target import compute_dno_target  # noqa: E402
from solver.gen_data.pipeline.time_selection import floor_saved_time_grid  # noqa: E402
from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS  # noqa: E402
from solver.gen_data.pipeline.trajectory_integration import resample_to_target_grid  # noqa: E402
from solver.gen_data.pipeline.trajectory_rollout import execute_adjustment_batch, execute_trajectory_batch  # noqa: E402
from solver.gen_data.trajectory_family_adapters import construct_jonswap_tma_trajectory_batch  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--edges", type=float, nargs="+", default=[0.02, 0.035, 0.05, 0.065, 0.075])
parser.add_argument("--per-bin", type=int, default=1, help="Seas per parameter group and slope bin.")
parser.add_argument("--seed", type=int, default=20261114)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
numerics = PAPER_ROLLOUT_NUMERICS["jonswap_tma"]
band = ResolvedBand(numerics.length, numerics.target_maximum_wavenumber)
modes = positive_mode_wavenumbers(band=band).size
rng = np.random.default_rng(args.seed)

samples, groups, slopes = [], [], []
for group, (regime, gamma, right) in JONSWAP_TMA_PARAMETER_GROUPS.items():
    for low, high in [bounds for bounds in zip(args.edges[:-1], args.edges[1:]) for _ in range(args.per_bin)]:
        slope = float(rng.uniform(low, high))
        while True:
            if regime == "shallow":
                peak = 2.0 * np.pi * int(rng.choice(PAPER_SHALLOW_PEAK_MODES)) / band.length
                depth = float(rng.uniform(*SHALLOW_DEPTH_WAVENUMBER_BOUNDS)) / peak
            else:
                peak = float(rng.uniform(*PEAK_WAVENUMBER_BOUNDS))
                depth = float(rng.uniform(*(FINITE_DEPTH_BOUNDS if regime == "finite" else DEEP_DEPTH_BOUNDS)))
            spectrum = jonswap_tma_spectrum(JonswapTmaParameters(
                depth=depth, significant_height=1.0, peak_wavenumber=peak, peak_enhancement=gamma,
                right_moving_fraction=right), band=band)
            height = 4.0 * slope / (np.sqrt(np.sum(spectrum.energy_fractions * spectrum.wavenumbers ** 2))
                                    * np.sqrt(max(right, 1.0 - right)))
            frequencies = finite_depth_angular_frequency(np.asarray([peak, band.maximum_wavenumber]), depth=depth,
                                                         gravity=1.0)
            if (height / (2.0 * depth) <= SHALLOW_RELATIVE_HEIGHT_BOUNDS[1]
                    and frequencies[1] >= PAPER_RELATIVE_FREQUENCY_MAXIMUM * frequencies[0]):
                break
        samples.append(JonswapTmaSample(JonswapTmaParameters(
            depth=depth, significant_height=height, peak_wavenumber=peak, peak_enhancement=gamma,
            right_moving_fraction=right), rng.uniform(0.0, 2.0 * np.pi, modes), rng.uniform(0.0, 2.0 * np.pi, modes)))
        groups.append(group)
        slopes.append(slope)

initial, valid = construct_jonswap_tma_trajectory_batch(tuple(samples), numerics, band=band)
peak_periods = np.asarray([2.0 * math.pi / float(finite_depth_angular_frequency(
    np.asarray([samples[i].parameters.peak_wavenumber]), depth=samples[i].parameters.depth, gravity=1.0)[0]) for i in valid])
endpoints = []
for start in range(0, len(valid), 32):
    endpoints += execute_adjustment_batch(
        initial.eta0[start:start + 32], initial.xi0[start:start + 32], initial.depths[start:start + 32],
        tuple(floor_saved_time_grid(20.0 * period, saved_dt=numerics.saved_dt) for period in peak_periods[start:start + 32]),
        nonlinear_ramp_times=10.0 * peak_periods[start:start + 32], nonlinear_ramp_order=4, config=numerics)
survivors = [(position, endpoint) for position, endpoint in enumerate(endpoints) if endpoint is not None]
produced = []
for start in range(0, len(survivors), 32):
    batch = survivors[start:start + 32]
    produced += execute_trajectory_batch(
        np.stack([e for _, (e, _) in batch]), np.stack([x for _, (_, x) in batch]),
        np.asarray([samples[valid[p]].parameters.depth for p, _ in batch]),
        tuple(floor_saved_time_grid(16.0 * peak_periods[p], saved_dt=numerics.saved_dt) for p, _ in batch), config=numerics)
kept = [valid[p] for (p, _), trajectory in zip(survivors, produced, strict=True) if trajectory is not None]
adjusted = [endpoint for (_, endpoint), trajectory in zip(survivors, produced, strict=True) if trajectory is not None]
print(f"initial states valid {len(valid)}/{len(samples)}; adjusted {len(survivors)}/{len(valid)}; "
      f"production accepted {len(kept)}/{len(survivors)}", flush=True)
depths = np.asarray([samples[i].parameters.depth for i in kept])
eta, xi, _ = compute_dno_target(resample_to_target_grid(jnp.asarray(np.stack([e for e, _ in adjusted])), config=numerics),
                                resample_to_target_grid(jnp.asarray(np.stack([x for _, x in adjusted])), config=numerics),
                                jnp.asarray(depths)[:, None], nx=1024, length=numerics.length, dno_order=6, pad_factor=8,
                                maximum_wavenumber=numerics.target_maximum_wavenumber)
times = jnp.arange(251) * 0.8
chunks = []  # 40 seas at a time: the batched pad-8 FFT plan for about 70 seas exceeds GPU memory
for start in range(0, len(kept), 40):
    params = ti.make_solver_params(1024, numerics.length, jnp.asarray(depths[start:start + 40])[:, None], dno_order=6,
                                   pad_factor=8, filter_fraction=FAMILY_CONFIGS["jonswap_tma"].filter_fraction)
    chunks.append({key: np.asarray(value) for key, value in jax.jit(lambda state, saved_times, p=params: ti.rollout(
        state, saved_times, p, save_gxi=True, substeps_per_interval=80, method="gl2_if",
        implicit_iterations=4, zero_mean_xi=True))(ti.State(eta[start:start + 40], xi[start:start + 40]), times).items()})
truth = {key: np.concatenate([chunk[key] for chunk in chunks], axis=1) for key in ("eta", "xi", "gxi")}
energy = 0.5 * np.sum(truth["xi"] * truth["gxi"] + truth["eta"] ** 2, axis=-1) * numerics.length / 1024
with np.errstate(invalid="ignore"):
    drift = np.abs(energy - energy[:1]).max(axis=0) / np.abs(energy[0])
finite = np.isfinite(truth["eta"]).all(axis=(0, 2))
print(f"truth finite {finite.sum()}/{finite.size}; energy drift > 1e-3 in {(~(drift <= 1e-3)).sum()} cases", flush=True)
parameters = [samples[i].parameters for i in kept]
np.savez(args.output / "jonswap_tma_trajs.npz", times=np.asarray(times), depths=depths,
         simulation_ids=np.arange(len(kept)), truth_eta=truth["eta"], truth_xi=truth["xi"], truth_energy_drift=drift,
         slope=np.asarray(slopes)[kept], drawn_slope=np.asarray(slopes), accepted=np.isin(np.arange(len(samples)), kept),
         drawn_regime=np.asarray([JONSWAP_TMA_PARAMETER_GROUPS[g][0] for g in groups]),
         drawn_right_moving_fraction=np.asarray([s.parameters.right_moving_fraction for s in samples]),
         group=np.asarray(groups)[kept], regime=np.asarray([JONSWAP_TMA_PARAMETER_GROUPS[groups[i]][0] for i in kept]),
         **{field: np.asarray([getattr(p, field) for p in parameters]) for field in JonswapTmaParameters._fields})
