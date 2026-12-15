"""32-case terminal eta errors of a model on the JAX path (FP64 GL2, batched network calls) against a cached panel.

Stands in for eval_classical_panel.py --hero-nnet when the model's shape does not fit the optimized CUDA kernel
(e.g. another trunk width or latent size). Writes the same <output>/<family>.json record under order "hero", so
scripts/score_epochs.sh summarizes it unchanged; its numbers differ from the kernel's arithmetic, so compare a
reshaped model with a baseline scored the same way.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/eval_jax_panel.py --families tanaka \
        --reference outputs/jonswap_slope_panel_20261114/reference_four_T200 --output OUT --hero-run RUN \
        --hero-checkpoint-dir CKPT
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.eval_suite import FAMILY_CONFIGS  # noqa: E402
from solver.evals.model_rollout import build_predict_gxi_batched, load_run, rollout_surrogate  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--families", nargs="+", required=True)
parser.add_argument("--reference", type=Path, required=True)
parser.add_argument("--frames", type=int, default=251)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--hero-run", type=Path, required=True)
parser.add_argument("--hero-checkpoint-dir", type=Path, required=True,
                    help="Full state: raw until weight EMA starts, then EMA.")
args = parser.parse_args()
hero = load_run(args.hero_run, checkpoint="best_weight_ema", checkpoint_dir=args.hero_checkpoint_dir)
predict = build_predict_gxi_batched(hero)
args.output.mkdir(parents=True, exist_ok=True)
for family in args.families:
    with np.load(args.reference / f"{family}_trajs.npz") as saved:
        times = jnp.asarray(saved["times"][:args.frames])
        depths = np.asarray(saved["depths"])
        truth = np.asarray(saved["truth_eta"][args.frames - 1])
        initial = ti.State(eta=jnp.asarray(saved["truth_eta"][0]), xi=jnp.asarray(saved["truth_xi"][0]))
    params = ti.make_solver_params(1024, 2 * np.pi, jnp.asarray(depths)[:, None], dno_order=1, pad_factor=1,
                                   filter_fraction=FAMILY_CONFIGS[family].filter_fraction)
    log_depth = jnp.log(jnp.asarray(depths))
    substeps = round(float(times[1] - times[0]) / 0.01)
    started = time.perf_counter()
    eta = np.asarray(jax.jit(lambda: rollout_surrogate(
        initial, times, params, lambda e, x: predict(e, x, log_depth), substeps=substeps))()["eta"][-1])
    finite = np.isfinite(eta).all(axis=-1) & ((eta + depths[:, None]).min(axis=-1) > 0)
    with np.errstate(invalid="ignore", over="ignore"):
        errors = np.linalg.norm(eta - truth, axis=-1) / np.linalg.norm(truth, axis=-1)
    (args.output / f"{family}.json").write_text(json.dumps({"family": family, "frames": args.frames, "orders": {"hero": {
        "terminal_eta_errors": [float(e) if ok else None for e, ok in zip(errors, finite)],
        "finite": int(finite.sum()),
        "median_finite": float(np.median(errors[finite])) if finite.any() else None,
        "wall_s": time.perf_counter() - started,
        "epoch": hero.epoch,
    }}}, indent=1))
