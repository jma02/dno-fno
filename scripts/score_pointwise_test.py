"""Score the paper's epoch-10 EMA and M3 against every stored M6 test label.

    CUDA_VISIBLE_DEVICES=1 uv run --no-sync scripts/score_pointwise_test.py
"""
from collections.abc import Callable
from importlib import import_module
from pathlib import Path
import sys
import time
from typing import Any

from flax import linen as nn
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "train-jax-10m")]
from solver.evals.model_rollout import load_run  # noqa: E402
from solver.gen_data.pipeline.dno_target import project_fixed_band  # noqa: E402
from solver.gen_data.pipeline.types import DatasetSplit, PhysicalFamilyId  # noqa: E402
from solver.solvers.dno_series_jax import build_grid, dno_series_eval  # noqa: E402
from util import _zero_mean_xi, load_dataset_arrays, make_normalizers  # noqa: E402

train = import_module("1d_dno_fno_jax_ema_grad")
RUN = ROOT / "outputs/c27_nested_b16_s004_c45_had0_normuon_fb_d384_e10_f32"
OUT = ROOT / "outputs/pointwise_test_fb384_e10"
BATCH = 120


def score_pointwise(run_dir: Path, split: DatasetSplit, out: Path) -> None:
    """Score the EMA in native arithmetic and with common FP64 analytic terms."""
    jax.config.update("jax_default_matmul_precision", "highest")
    run = load_run(run_dir, checkpoint="weight_ema")
    dataset = ROOT / run.config["dataset"]
    data = load_dataset_arrays(dataset)
    rows = np.flatnonzero(data["dataset_split"] == split.value)
    family = np.load(dataset / "family_id.npy", mmap_mode="r")[rows]
    nx = len(data["x"])
    normalize, _, _ = make_normalizers(run.stats, run.norm_mode)
    train.register_fused_multiplier()
    apply = train.build_apply_model(run.model, fused_multiplier=True)
    _, k = build_grid(nx, run.model.domain_length)

    def correction_only(next_fun: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any],
                        context: nn.module.InterceptorContext) -> Any:
        # Extract R directly. Subtracting the baseline from a rounded prediction loses precision.
        if context.method_name in ("_linear_baseline", "_g1_baseline"):
            return jnp.zeros_like(args[0])
        return next_fun(*args, **kwargs)

    @jax.jit
    def score(eta: jax.Array, xi: jax.Array, centered: jax.Array, depth: jax.Array, log_h: jax.Array,
              packed: jax.Array, label: jax.Array) -> jax.Array:
        filters = train.batch_depth_filters(run.model, run.params, log_h, nx, packed, fused=True)
        inputs = normalize(eta, centered)
        scale = jnp.float64(run.model.target_scale)
        training = apply({"params": run.params}, inputs, log_h, prepared_filters=filters)[..., 0] * scale
        with nn.intercept_methods(correction_only):
            correction = apply({"params": run.params}, inputs, log_h, prepared_filters=filters)[..., 0] * scale
        # As in the label generator, project the stored inputs before evaluating the series.
        e, x = (project_fixed_band(a.astype(jnp.float64), k, maximum_wavenumber=128) for a in (eta, xi))
        terms = dno_series_eval(e, x, k, depth[:, None], 3, pad_factor=8, return_terms=True)
        baseline = terms[:, 0] + terms[:, 1]
        m3 = baseline + terms[:, 2] + terms[:, 3]
        fields = jnp.stack((training, baseline + correction, m3, label), axis=1)
        coeff = jnp.fft.rfft(fields, axis=-1)[..., :385]
        target = coeff[:, -1:]
        return jnp.linalg.norm(coeff[:, :-1] - target, axis=-1) / jnp.linalg.norm(target, axis=-1)

    print(f"Epoch {run.epoch} EMA, {len(rows)} {split.value} snapshots", flush=True)
    start = time.perf_counter()
    errors = np.empty((len(rows), 3))
    for i in range(0, len(rows), BATCH):
        idx = rows[i:i+BATCH]
        eta, xi, depth, label = (data[name][idx] for name in ("eta", "xi", "depth", "gxi"))
        log_h = np.log(depth.astype(np.float32))[:, None]
        packed = train.pack_filter_rows(log_h, 1, run.model.h_clip_max)
        errors[i:i+BATCH] = score(eta, xi, _zero_mean_xi(xi), depth, log_h, packed, label)
        if i % (1000 * BATCH) == 0:
            print(f"{i + len(idx)}/{len(rows)} in {time.perf_counter() - start:.1f} s", flush=True)
    if not np.isfinite(errors).all() or (errors <= 0).any():
        raise FloatingPointError(f"Invalid {split.value} error for the paired comparison")
    out.mkdir(exist_ok=True)
    np.savez(out / "paired.npz", rows=rows, family=family, training=errors[:, 0], learned=errors[:, 1], m3=errors[:, 2])
    print("family count training-mean shared-baseline-mean median p95 M3-mean M3-median geometric-mean-ratio wins")
    for group in [*PhysicalFamilyId, None]:
        original, learned, ref = (errors if group is None else errors[family == group]).T
        print(group.name if group else "ALL", len(ref), original.mean(), learned.mean(), np.median(learned),
              np.quantile(learned, 0.95), ref.mean(), np.median(ref), np.exp(np.log(learned / ref).mean()),
              np.sum(learned < ref))


if __name__ == "__main__":
    score_pointwise(RUN, DatasetSplit.TEST, OUT)
