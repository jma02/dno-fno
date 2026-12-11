"""Panel classical CS-order terminal eta errors against a cached M6 panel reference (FP64, GL2, pad 8).

Same rollout as scripts/eval_cs_orders.py, but initial states, depths and the M6 truth come from a saved
reference archive (REFERENCE/<family>_trajs.npz) instead of recomputing M6. One JSON per family; orders
already present in it are skipped. The median is over cases that stay finite with positive depth.
--optimized evaluates the timed configuration instead: the pad-1 optimized kernel
(scripts/classical_optimized.py), one case at a time with depth traced, so each method compiles once. --hero-nnet adds
the selected hero on that kernel as "hero".
Substeps follow the archive's frame spacing (internal step 0.01), so longer-horizon archives work unchanged.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/eval_classical_panel.py --families stokes tanaka \
        --reference outputs/panel_reference \
        --output outputs/hero37_classical_panel_20261027
"""
import argparse
from functools import partial
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")  # the per-case executables outgrow a shared GPU under BFC
# The hero's depth tables come from eager f32 GEMMs. Autotuning them under GPU contention sometimes picks another
# algorithm, which moves single-case errors by up to 3% between processes; the untuned default is reproducible.
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scripts.benchmark_classical import classical_hat  # noqa: E402
from scripts.classical_optimized import hero_network, optimized_rollout, pad_trunk  # noqa: E402
from solver.evals.model_rollout import load_run  # noqa: E402
from solver.evals.eval_suite import FAMILY_CONFIGS, HELD_OUT_FAMILY_CONFIGS  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference", type=Path, required=True,
                    help="Directory containing cached M6 <family>_trajs.npz archives.")
parser.add_argument("--families", nargs="+", required=True)
parser.add_argument("--orders", type=int, nargs="*", default=[1, 2, 3, 4, 5])
parser.add_argument("--frames", type=int, default=251)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--optimized", action="store_true", help="Pad-1 optimized kernel, batch one per case.")
parser.add_argument("--hero-nnet", type=int, default=0, help="Also evaluate the hero with this many network CTAs.")
parser.add_argument("--hero-run", type=Path, default=ROOT / "outputs/c27_nested_b16_ema_low_lr_ep60_20261014")
parser.add_argument("--hero-checkpoint-dir", type=Path,
                    help="Full-state checkpoint directory; selects its weight EMA. Defaults to rollout_best_epoch37_ckpt.")
args = parser.parse_args()
hero = pad_trunk(load_run(args.hero_run, checkpoint="best_weight_ema",
                          checkpoint_dir=args.hero_checkpoint_dir or args.hero_run / "rollout_best_epoch37_ckpt")) if args.hero_nnet else None
args.output.mkdir(parents=True, exist_ok=True)
for family in args.families:
    cfg = (FAMILY_CONFIGS | HELD_OUT_FAMILY_CONFIGS)[family]
    with np.load(args.reference / f"{family}_trajs.npz") as saved:
        times = jnp.asarray(saved["times"][:args.frames])
        depths = np.asarray(saved["depths"])
        truth = np.asarray(saved["truth_eta"][args.frames - 1])
        initial = ti.State(eta=jnp.asarray(saved["truth_eta"][0]), xi=jnp.asarray(saved["truth_xi"][0]))
    substeps = round(float(times[1] - times[0]) / 0.01)
    out = args.output / f"{family}.json"
    record = json.loads(out.read_text()) if out.exists() else {"family": family, "frames": args.frames, "orders": {}}
    for order in [*args.orders, *(["hero"] if hero else [])]:
        if str(order) in record["orders"]:
            continue
        started = time.perf_counter()
        if args.optimized or order == "hero":
            series = 1 if order == "hero" else int(order)

            def case_rollout(state: ti.State, depth: jax.Array) -> jax.Array:
                # Depth is traced, so one compilation (the hero's depth tables included) serves every case. Only eta
                # is scored, so the saved-frame Gxi (predict_hat) is never used; the hero's takes the M1 series.
                params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=series, pad_factor=1,
                                               filter_fraction=cfg.filter_fraction)
                predict_hat = partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024, order=series,
                                      pad_factor=1, backend="interleaved_cufftdx", precision="fp64")
                network = hero_network(hero, jnp.log(depth)) if order == "hero" else None
                return optimized_rollout(state, times, params=params, substeps=substeps, predict_hat=predict_hat,
                                         network=network, nnet=args.hero_nnet)["eta"][-1, 0]

            compiled = jax.jit(case_rollout)
            eta = np.stack([np.asarray(compiled(ti.State(initial.eta[case:case + 1], initial.xi[case:case + 1]),
                                                jnp.asarray(depths[case:case + 1]))) for case in range(depths.shape[0])])
        else:  # 40 cases per batch: the pad-8 FFT plans for about 70 cases exceed GPU memory
            eta = []
            for start in range(0, depths.shape[0], 40):
                params = ti.make_solver_params(1024, 2 * np.pi, jnp.asarray(depths[start:start + 40])[:, None],
                                               dno_order=order, pad_factor=8, filter_fraction=cfg.filter_fraction)
                runner = jax.jit(lambda state, saved_times, p=params: ti.rollout(
                    state, saved_times, p, save_gxi=False, substeps_per_interval=substeps, method="gl2_if",
                    implicit_iterations=4, zero_mean_xi=True)["eta"][-1])
                eta.append(np.asarray(runner(ti.State(initial.eta[start:start + 40], initial.xi[start:start + 40]), times)))
            eta = np.concatenate(eta)
        finite = np.isfinite(eta).all(axis=-1) & ((eta + depths[:, None]).min(axis=-1) > 0)
        with np.errstate(invalid="ignore", over="ignore"):
            errors = np.linalg.norm(eta - truth, axis=-1) / np.linalg.norm(truth, axis=-1)
        record["orders"][str(order)] = {
            "terminal_eta_errors": [float(e) if ok else None for e, ok in zip(errors, finite)],
            "finite": int(finite.sum()),
            "median_finite": float(np.median(errors[finite])) if finite.any() else None,
            "wall_s": time.perf_counter() - started,
        }
        if order == "hero" and hero is not None:
            record["orders"]["hero"]["epoch"] = hero.epoch
        out.write_text(json.dumps(record, indent=1))
        print(f"{family} {order}: finite {finite.sum()}/{finite.size} median {record['orders'][str(order)]['median_finite']:.4e} "
              f"wall {record['orders'][str(order)]['wall_s']:.1f}s", flush=True)
