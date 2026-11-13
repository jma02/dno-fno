"""Device time per phase of the optimized rollout kernel (scripts/classical_optimized.cu, -DDNO_PHASE_TIMING).

Builds a timing variant of the kernel for --sm, runs the paper model and M1-M6 on the first JONSWAP/TMA T = 200
reference case for --frames saved frames, and prints microseconds per right-hand side (five per step). Solver CTA 0:
A (rotation and first inverse passes), B (second inverse and first forward passes, all orders), C (second forward
pass, G_m and the next inverse pass, all orders, including the wait for the network correction at the last order),
D (Bernoulli term), E (GL2 update), barrier (grid-barrier waits). First trunk CTA of the network: wait (for the stage
spectra), N2 head, N3 context and branch filters, N4 tail, N5 branch forward FFTs, each including its grid barrier.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/phase_timing_optimized.py --sm 89 --output outputs/phase_timing_ada
"""
import argparse
import ctypes
from functools import partial
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scripts import classical_optimized  # noqa: E402
from solver.evals.eval_suite import FAMILY_CONFIGS  # noqa: E402
from solver.evals.model_rollout import load_run  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402

SLOTS = {0: "A", 1: "B", 2: "C", 3: "D", 4: "E", 7: "barrier",
         8: "net wait", 10: "N2 head", 11: "N3 filters", 12: "N4 tail", 13: "N5 branch FFTs"}
jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sm", type=int, required=True)
parser.add_argument("--frames", type=int, default=26)
parser.add_argument("--nnet", type=int, default=64)
parser.add_argument("--run", type=Path, default=ROOT / "outputs/c27_nested_b16_steep_stokes_20261105")
parser.add_argument("--source", type=Path, default=classical_optimized.SOURCE, help="A variant of the kernel source.")
parser.add_argument("--define", nargs="*", default=[], help="Extra macros for a --source variant.")
parser.add_argument("--methods", nargs="+", default=["model", "1", "2", "3", "4", "5", "6"])
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
library = ROOT / f"outputs/classical_optimized/{'_'.join([args.source.stem, 'phase', f'sm{args.sm}', *args.define])}.so"
classical_optimized.SOURCE = args.source
classical_optimized.build(args.sm, library, ("-DDNO_PHASE_TIMING", *(f"-D{name}" for name in args.define)))
classical_optimized.LIBRARY = library
handle = ctypes.CDLL(str(library))


def phase_ns() -> np.ndarray:
    host = (ctypes.c_ulonglong * 24)()
    if handle.classical_optimized_phase_ns(host):
        raise RuntimeError("could not read phase_ns")
    return np.asarray(host, dtype=np.float64)


loaded = load_run(args.run, checkpoint="best_weight_ema", checkpoint_dir=args.run / "epoch38_ckpt")
with np.load(ROOT / "outputs/steep_stokes_figures_20261105/reference_T200/jonswap_tma_trajs.npz") as saved:
    times = jnp.asarray(saved["times"][:args.frames])
    depth = jnp.asarray(saved["depths"][:1])
    initial = ti.State(jnp.asarray(saved["truth_eta"][0, :1]), jnp.asarray(saved["truth_xi"][0, :1]))
substeps = round(float(times[1] - times[0]) / 0.01)
rhs = (args.frames - 1) * substeps * 5
results = {"device": jax.devices()[0].device_kind, "rhs": rhs, "nnet": args.nnet, "source": args.source.name,
           "defines": args.define, "methods": {}}
for name in (method if method == "model" else int(method) for method in args.methods):
    params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=name if isinstance(name, int) else 1,
                                   pad_factor=1, filter_fraction=FAMILY_CONFIGS["jonswap_tma"].filter_fraction)
    network = classical_optimized.hero_network(loaded, jnp.log(depth)) if name == "model" else None
    # Saved-frame Gxi is irrelevant to the kernel's phases, so it is skipped with an identity.
    run = jax.jit(partial(classical_optimized.optimized_rollout, params=params, substeps=substeps,
                          predict_hat=lambda eta, xi: xi, network=network, nnet=args.nnet))
    jax.block_until_ready(run(initial, times))
    before, started = phase_ns(), time.perf_counter()
    out = jax.block_until_ready(run(initial, times))
    wall = time.perf_counter() - started
    args.output.mkdir(parents=True, exist_ok=True)
    np.savez(args.output / f"{name}_eta.npz", eta=np.asarray(out["eta"]))
    per_rhs = (phase_ns() - before) / rhs / 1e3
    phases = {SLOTS.get(slot, f"slot {slot}"): float(per_rhs[slot]) for slot in range(24)
              if slot in SLOTS and (name == "model" or slot < 8) or per_rhs[slot] > 0}
    results["methods"][f"M{name}" if name != "model" else name] = {"wall_us_per_rhs": wall / rhs * 1e6, "phases": phases}
    print(f"{results['device']} {name}: wall {wall / rhs * 1e6:.2f} us/RHS; "
          + ", ".join(f"{label} {value:.2f}" for label, value in phases.items()), flush=True)
args.output.mkdir(parents=True, exist_ok=True)
(args.output / "phase_timing.json").write_text(json.dumps(results, indent=1))
