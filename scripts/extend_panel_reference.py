"""Rerun a cached 32-case M6 panel reference (FP64, GL2, pad 8) to a longer horizon from its frame-0 states.

Frames are spaced 0.8 (80 internal steps of 0.01), matching the T=200 families. Writes the keys that
scripts/eval_classical_panel.py and scripts/time_single_rollouts.py read, and checks the shared frames
against the cached reference.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/extend_panel_reference.py --family stokes \
        --output outputs/hero_persistent_20261103/reference_T200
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
from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference", type=Path, default=ROOT / "outputs/shared_samzheng_20261026/reference")
parser.add_argument("--family", required=True)
parser.add_argument("--tmax", type=float, default=200.0)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
with np.load(args.reference / f"{args.family}_trajs.npz") as saved:
    cached = {key: saved[key] for key in ("times", "depths", "simulation_ids", "truth_eta")}
    initial = ti.State(eta=jnp.asarray(saved["truth_eta"][0]), xi=jnp.asarray(saved["truth_xi"][0]))
times = jnp.arange(round(args.tmax / 0.8) + 1) * 0.8
params = ti.make_solver_params(1024, 2 * np.pi, jnp.asarray(cached["depths"])[:, None], dno_order=6, pad_factor=8,
                               filter_fraction=FAMILY_CONFIGS[args.family].filter_fraction)
truth = jax.jit(lambda state, saved_times: ti.rollout(
    state, saved_times, params, save_gxi=True, substeps_per_interval=80, method="gl2_if",
    implicit_iterations=4, zero_mean_xi=True))(initial, times)
truth = {key: np.asarray(value) for key, value in truth.items()}
shared = cached["truth_eta"][::10]
mismatch = np.abs(truth["eta"][:len(shared)] - shared).max() / np.abs(shared).max()
print(f"{args.family}: max relative mismatch vs cached reference over t<={float(cached['times'][-1]):g}: {mismatch:.2e}")
arrays = {"times": np.asarray(times), "depths": cached["depths"], "simulation_ids": cached["simulation_ids"],
          **{f"truth_{key}": truth[key] for key in ("eta", "xi", "gxi")}}
np.savez(args.output / f"{args.family}_trajs.npz", **arrays)
