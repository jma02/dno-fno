"""Hero JAX rollout to T=200 with default (TF32 on GPU) vs highest (true FP32) matmul precision.

Arguments are family/reference-directory pairs; prints per family the median terminal eta error at each precision and
the gap between the two rollouts, all relative to the truth norm.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/hero_matmul_precision.py \
        stokes outputs/hero_persistent_20261103/reference_T200 tanaka outputs/shared_samzheng_20261026/reference
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.eval_suite import FAMILY_CONFIGS  # noqa: E402
from solver.evals.model_rollout import build_predict_gxi_batched, load_run, rollout_surrogate  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402
from solver.solvers.dno_series_jax import build_grid, make_linear_dno_symbol  # noqa: E402

jax.config.update("jax_enable_x64", True)
run = ROOT / "outputs/c27_nested_b16_ema_low_lr_ep60_20261014"
predict = build_predict_gxi_batched(load_run(run, checkpoint="best_weight_ema",
                                             checkpoint_dir=run / "rollout_best_epoch37_ckpt"))
_, k_values = build_grid(1024, 2 * np.pi)
k = jnp.asarray(k_values)
for family, reference in zip(sys.argv[1::2], sys.argv[2::2], strict=True):
    with np.load(Path(reference) / f"{family}_trajs.npz") as saved:
        times, depths = saved["times"], saved["depths"]
        initial = ti.State(jnp.asarray(saved["truth_eta"][0]), jnp.asarray(saved["truth_xi"][0]))
        truth = saved["truth_eta"][-1]
    depth = jnp.asarray(depths)[:, None]
    params = ti.SolverParams(nx=1024, length=2 * np.pi, depth=depth, gravity=1.0, dno_order=6, pad_factor=8,
                             filter_fraction=FAMILY_CONFIGS[family].filter_fraction, k=k,
                             g0=make_linear_dno_symbol(k, depth))
    final = {}
    for precision in ("default", "highest"):
        with jax.default_matmul_precision(precision):
            final[precision] = np.asarray(jax.jit(lambda: rollout_surrogate(
                initial, jnp.asarray(times), params, lambda e, x: predict(e, x, jnp.log(jnp.asarray(depths))),
                substeps=round(float(times[1] - times[0]) / 0.01)))()["eta"][-1])
    norm = np.linalg.norm(truth, axis=-1)
    print(family, json.dumps({
        **{p: float(np.nanmedian(np.linalg.norm(eta - truth, axis=-1) / norm)) for p, eta in final.items()},
        "median_gap": float(np.nanmedian(np.linalg.norm(final["default"] - final["highest"], axis=-1) / norm)),
    }), flush=True)
