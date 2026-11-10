"""Controlled deep-water Stokes steepness sweep with an FP64 CS reference to T=200 (M6 by default).

Training drew deep Stokes carrier modes 3-20, depth 4-50, amplitude <= 0.011494 and k a <= 0.15. Here modes 12, 16 and
20 at depth 10 and phase 0 sweep k a geometrically over [0.03, 0.30]; at modes 16 and 20 the training amplitude cap
alone allows k a 0.18 and 0.23, so the first points past 0.15 extrapolate steepness only. States are built and
projected exactly as the dataset builds them (generate_static_stokes_batch). Writes the archive keys that
scripts/eval_classical_panel.py reads, plus carrier_modes, amplitudes and steepness.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/stokes_steepness_sweep.py --output outputs/stokes_steepness_sweep_20261103
    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/eval_classical_panel.py --reference outputs/stokes_steepness_sweep_20261103 \
        --families stokes --hero-nnet 64 --output outputs/stokes_steepness_sweep_20261103/errors
--kh sweeps the finite-depth branch instead (e.g. --modes 16 20 24 --kh 1.5 --steepness 0.03 0.25 10).
"""
import argparse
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
from solver.gen_data.pipeline.dno_target import compute_dno_target  # noqa: E402
from solver.gen_data.stokes_batch_generator import (  # noqa: E402
    PAPER_STATIC_STOKES_MAXIMUM_WAVENUMBER, PAPER_STATIC_STOKES_NX, _construct_stokes_batch,
)
from solver.gen_data.stokes_sampling import PAPER_DOMAIN_LENGTH, PAPER_GRAVITY  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402
from solver.solvers.dno_series_jax import build_grid  # noqa: E402

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--modes", type=int, nargs="+", default=[12, 16, 20])
parser.add_argument("--steepness", type=float, nargs=3, default=[0.03, 0.30, 10], metavar=("LOW", "HIGH", "COUNT"))
parser.add_argument("--depth", type=float, default=10.0)
parser.add_argument("--kh", type=float, help="Finite-depth branch at fixed k h (depth = kh / mode) instead of --depth.")
parser.add_argument("--dno-order", type=int, default=6)
parser.add_argument("--filter-fraction", type=float, help="Rollout cutoff as a fraction of Nyquist; initial inputs retain modes through 128.")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
modes, steepness = (array.ravel() for array in np.meshgrid(
    args.modes, np.geomspace(args.steepness[0], args.steepness[1], int(args.steepness[2])), indexing="ij"))
amplitudes = steepness / modes  # k = mode on the 2 pi domain
depths = args.kh / modes if args.kh else np.full(modes.size, args.depth)
x, _ = build_grid(PAPER_STATIC_STOKES_NX, PAPER_DOMAIN_LENGTH)
eta, xi = _construct_stokes_batch(jnp.asarray(x), jnp.zeros(modes.size), jnp.asarray(modes, dtype=jnp.int32),
                                  jnp.asarray(amplitudes), PAPER_DOMAIN_LENGTH, jnp.asarray(depths), PAPER_GRAVITY, 1 if args.kh else 0)
eta, xi, _ = compute_dno_target(eta, xi, jnp.asarray(depths)[:, None], nx=PAPER_STATIC_STOKES_NX,
                                length=PAPER_DOMAIN_LENGTH, dno_order=6, pad_factor=8,
                                maximum_wavenumber=PAPER_STATIC_STOKES_MAXIMUM_WAVENUMBER)
cfg = FAMILY_CONFIGS["stokes"]
times = jnp.arange(round(cfg.tmax / cfg.dt) + 1) * cfg.dt
params = ti.make_solver_params(PAPER_STATIC_STOKES_NX, PAPER_DOMAIN_LENGTH, jnp.asarray(depths)[:, None], dno_order=args.dno_order,
                               pad_factor=8, filter_fraction=cfg.filter_fraction if args.filter_fraction is None else args.filter_fraction)
truth = jax.jit(lambda state, saved_times: ti.rollout(
    state, saved_times, params, save_gxi=False, substeps_per_interval=cfg.substeps, method="gl2_if",
    implicit_iterations=4, zero_mean_xi=True))(ti.State(eta, xi), times)
truth = {key: np.asarray(value) for key, value in truth.items()}
finite = np.isfinite(truth["eta"][-1]).all(-1)
print(f"truth finite {finite.sum()}/{finite.size}; k a {steepness.min():.3f}-{steepness.max():.3f}; "
      f"amplitude above training cap 0.011494: {(amplitudes > 0.011494).sum()} cases")
arrays = {"times": np.asarray(times), "depths": depths, "simulation_ids": np.arange(modes.size),
          "truth_eta": truth["eta"], "truth_xi": truth["xi"], "carrier_modes": modes, "amplitudes": amplitudes,
          "steepness": steepness}
np.savez(args.output / "stokes_trajs.npz", **arrays)
