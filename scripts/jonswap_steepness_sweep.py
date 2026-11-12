"""JONSWAP/TMA peak-steepness sweep past the training range, with an FP64 M6 reference to T = 200.

Training drew peak steepness k_p H_s / 2 <= 0.08. Twelve base seas, four per depth regime, keep every other parameter
inside its training range at every level: finite and deep seas draw k_p from [10, 12], so H_s <= 0.03 up to steepness
0.15, and shallow seas draw k_p h from [0.9, 1.5], so H_s / (2h) <= 0.16 up to 0.144. Each base sea keeps its phases,
depth, peak enhancement and direction split; only H_s changes, set to 2 s / k_p at each steepness s. States are built,
adjusted (Dommermuth, 20 T_p on 2048 points) and restricted to |k| <= 128 on 1024 points as the dataset builds them,
then run with M6 at pad 8 to T = 200 like the 32-case panel reference. Seas the adjustment stage rejects are dropped.
Writes the archive keys that scripts/eval_classical_panel.py reads, plus the sweep parameters and truth_energy_drift,
the largest relative Hamiltonian drift of the reference over the saved frames.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/jonswap_steepness_sweep.py --output outputs/jonswap_steepness_sweep_20261112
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
    PAPER_PEAK_ENHANCEMENTS, PAPER_RIGHT_MOVING_FRACTIONS, PAPER_SHALLOW_PEAK_MODES, JonswapTmaParameters, ResolvedBand,
    finite_depth_angular_frequency,
)
from solver.gen_data.jonswap_tma_sampling import DEEP_DEPTH_BOUNDS, FINITE_DEPTH_BOUNDS, JonswapTmaSample  # noqa: E402
from solver.gen_data.pipeline.dno_target import compute_dno_target  # noqa: E402
from solver.gen_data.pipeline.time_selection import floor_saved_time_grid  # noqa: E402
from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS  # noqa: E402
from solver.gen_data.pipeline.trajectory_integration import resample_to_target_grid  # noqa: E402
from solver.gen_data.pipeline.trajectory_rollout import execute_adjustment_batch  # noqa: E402
from solver.gen_data.trajectory_family_adapters import construct_jonswap_tma_trajectory_batch  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--steepness", type=float, nargs="+", default=[0.04, 0.06, 0.08, 0.10, 0.12, 0.14])
parser.add_argument("--per-regime", type=int, default=4)
parser.add_argument("--seed", type=int, default=20261112)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
numerics = PAPER_ROLLOUT_NUMERICS["jonswap_tma"]
band = ResolvedBand(numerics.length, numerics.target_maximum_wavenumber)
rng = np.random.default_rng(args.seed)
groups = [(gamma, right) for gamma in PAPER_PEAK_ENHANCEMENTS for right in PAPER_RIGHT_MOVING_FRACTIONS]
base = []  # (regime, peak wavenumber, depth, peak enhancement, right-moving fraction, phases right, phases left)
for regime in ("shallow", "finite", "deep"):
    for group in rng.choice(len(groups), size=args.per_regime, replace=False):
        while True:
            if regime == "shallow":
                peak = float(rng.choice(PAPER_SHALLOW_PEAK_MODES))
                depth = float(rng.uniform(0.9, 1.5)) / peak
            else:
                peak = float(rng.uniform(10.0, 12.0))
                depth = float(rng.uniform(*(FINITE_DEPTH_BOUNDS if regime == "finite" else DEEP_DEPTH_BOUNDS)))
            frequencies = finite_depth_angular_frequency(np.asarray([peak, band.maximum_wavenumber]), depth=depth, gravity=1.0)
            if frequencies[1] >= 2.5 * frequencies[0]:
                break
        base.append((regime, peak, depth, *groups[group], *rng.uniform(0.0, 2.0 * np.pi, size=(2, 128))))
cases = [(b, s) for b in range(len(base)) for s in args.steepness]
samples = tuple(JonswapTmaSample(JonswapTmaParameters(depth=base[b][2], significant_height=2.0 * s / base[b][1],
                                                      peak_wavenumber=base[b][1], peak_enhancement=base[b][3],
                                                      right_moving_fraction=base[b][4]), base[b][5], base[b][6])
                for b, s in cases)
initial, valid = construct_jonswap_tma_trajectory_batch(samples, numerics, band=band)
peak_periods = np.asarray([2.0 * math.pi / float(finite_depth_angular_frequency(
    np.asarray([samples[i].parameters.peak_wavenumber]), depth=samples[i].parameters.depth, gravity=1.0)[0]) for i in valid])
endpoints = execute_adjustment_batch(
    initial.eta0, initial.xi0, initial.depths,
    tuple(floor_saved_time_grid(20.0 * period, saved_dt=numerics.saved_dt) for period in peak_periods),
    nonlinear_ramp_times=10.0 * peak_periods, nonlinear_ramp_order=4, config=numerics)
kept = [i for i, endpoint in zip(valid, endpoints, strict=True) if endpoint is not None]
adjusted = [endpoint for endpoint in endpoints if endpoint is not None]
print(f"initial states valid {len(valid)}/{len(cases)}; adjusted {len(kept)}/{len(valid)}; "
      f"dropped (base, steepness): {[cases[i] for i in range(len(cases)) if i not in kept]}", flush=True)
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
arrays = {"times": np.asarray(times), "depths": depths, "simulation_ids": np.arange(len(kept)),
          "truth_eta": truth["eta"], "truth_xi": truth["xi"], "truth_energy_drift": drift,
          "steepness": np.asarray([cases[i][1] for i in kept]), "base_case": np.asarray([cases[i][0] for i in kept]),
          "regime": np.asarray([base[cases[i][0]][0] for i in kept]),
          "peak_wavenumber": np.asarray([samples[i].parameters.peak_wavenumber for i in kept]),
          "peak_enhancement": np.asarray([samples[i].parameters.peak_enhancement for i in kept]),
          "right_moving_fraction": np.asarray([samples[i].parameters.right_moving_fraction for i in kept]),
          "significant_height": np.asarray([samples[i].parameters.significant_height for i in kept])}
np.savez(args.output / "jonswap_tma_trajs.npz", **arrays)
