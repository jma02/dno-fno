"""Compare frozen FB384 EMAs with only the learned potential spectrum changed.

    JAX_PLATFORMS=cpu uv run --no-sync python scripts/check_fb384_spectrum.py outputs/fb384_projected/epoch1
"""
import argparse
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from score_pointwise_test import ROOT, train
from solver.evals.model_rollout import load_run
from solver.gen_data.pipeline.types import DatasetSplit, PhysicalFamilyId
from util import load_dataset_arrays, make_normalizers


def projected_spectrum(xi: jax.Array) -> jax.Array:
    """Physical Fourier coefficients on [0, 2pi), cast only after projection and gauge removal."""
    spectrum = jnp.fft.rfft(xi.astype(jnp.float64), norm="forward")
    k = jnp.arange(spectrum.shape[-1])
    return jnp.where((k > 0) & (k <= train.STATE_K_MAX), spectrum, 0).astype(jnp.complex64)


def check(path: Path) -> None:
    run = load_run(path, checkpoint="weight_ema")
    args = argparse.Namespace(**run.config)
    model = run.model
    dataset = ROOT / args.dataset
    data = load_dataset_arrays(dataset)
    nx = len(data["x"])
    family = np.load(dataset / "family_id.npy", mmap_mode="r")
    normalize, _, _ = make_normalizers(run.stats, run.norm_mode)
    apply = train.build_apply_model(model)

    @jax.jit
    def errors(params: dict[str, Any], eta: jax.Array, xi: jax.Array, label: jax.Array,
               depth: jax.Array) -> jax.Array:
        e, x, baseline = train.prepare_cs_inputs(eta, xi, depth, model.domain_length)
        inputs = normalize(e.astype(jnp.float32), x.astype(jnp.float32))
        log_depth = jnp.log(depth.astype(jnp.float32))
        filters = train.depth_filters(model, params, log_depth, nx)
        reconstructed = jnp.fft.rfft(inputs[..., 1] * model.xi_scale, norm="forward")
        masked = jnp.where(jnp.arange(reconstructed.shape[-1]) <= train.STATE_K_MAX, reconstructed, 0)
        predictions = []
        for spectrum in (None, masked, projected_spectrum(xi)):
            correction = apply({"params": params}, inputs, log_depth, prepared_filters=filters,
                               correction_only=True, xi_spectrum=spectrum)
            predictions.append(baseline + jnp.float64(model.target_scale) * correction[..., 0])
        target = jnp.fft.rfft(label.astype(jnp.float64))
        residual = jnp.fft.rfft(jnp.stack(predictions)) - target
        return jnp.stack([jnp.linalg.norm(residual[..., :end], axis=-1) /
                          jnp.linalg.norm(target[..., :end], axis=-1) for end in (129, 385)])

    print(f"\n{path}  EMA epoch {run.epoch}", flush=True)
    print("family cutoff n mean_current mean_masked mean_direct direct_wins_vs_current", flush=True)
    rng = np.random.default_rng(71558)
    validation = data["dataset_split"] == DatasetSplit.VALIDATION.value
    for group in sorted(PhysicalFamilyId, key=lambda g: g != PhysicalFamilyId.TANAKA):
        rows = rng.choice(np.flatnonzero(validation & (family == group)), 4096, replace=False)
        results = np.concatenate([
            np.asarray(errors(run.params, data["eta"][idx], data["xi"][idx], data["gxi"][idx],
                              data["depth"][idx, None])) for idx in np.split(rows, 64)
        ], axis=-1)
        if not np.isfinite(results).all():
            raise FloatingPointError(f"Nonfinite errors for {group.name}")
        for cutoff, values in zip((128, 384), results, strict=True):
            print(group.name, cutoff, len(rows), *(f"{m:.6e}" for m in values.mean(axis=1)),
                  (values[2] < values[0]).sum(), flush=True)

    # Reproduce a non-rollout step after warmup, including two-way row weights.
    def loss(params: dict[str, Any], eta: jax.Array, xi: jax.Array, label: jax.Array, depth: jax.Array,
             families: jax.Array, weights: jax.Array, *, direct: bool) -> jax.Array:
        predictor = partial(apply, xi_spectrum=projected_spectrum(xi)) if direct else apply
        components = train.build_loss_function(args, predictor, nx, model.domain_length, run.stats, jnp.float32)
        fit, mode, translation, momentum = components(params, eta, xi, label, depth, families, row_weight=weights)[:4]
        return (fit + args.mode_balanced_weight * mode + args.translation_tangent_weight * translation
                + args.phase_mechanism_weight * momentum)

    @jax.jit
    def gradients(params: dict[str, Any], *fields: jax.Array) -> jax.Array:
        vectors = []
        for direct in (False, True):
            objective = jax.vmap(partial(loss, direct=direct), in_axes=(None,) + (0,) * len(fields), axis_name="batch")
            grad = jax.grad(lambda p: objective(p, *fields).sum())(params)
            vectors.append(ravel_pytree(grad)[0].astype(jnp.float64))
        a, b = vectors
        norm = jnp.linalg.norm(a)
        return jnp.stack((jnp.linalg.norm(a - b) / norm, jnp.vdot(a, b) / (norm * jnp.linalg.norm(b))))

    train_rows = np.flatnonzero(data["dataset_split"] == DatasetSplit.TRAIN.value)
    groups = np.load(dataset / "parameter_group_id.npy", mmap_mode="r")

    def two_way(indices: np.ndarray) -> np.ndarray:
        names = groups[indices]
        return np.char.endswith(names, "__right_0p5") | np.isin(names, ["main_m2_q1", "main_m3_q1", "main_m3_q2"])

    count = sum(np.count_nonzero(two_way(chunk)) for chunk in np.array_split(train_rows, 32))
    weight_mean = 1 + (args.counter_propagating_weight - 1) * count / len(train_rows)
    changes = []
    for idx in rng.choice(train_rows, (6, args.batch_size), replace=False):
        weights = (np.where(two_way(idx), args.counter_propagating_weight, 1) / weight_mean).astype(np.float32)
        fields = (data["eta"][idx], data["xi"][idx], data["gxi"][idx], data["depth"][idx, None], family[idx], weights)
        changes.append(np.asarray(gradients(run.params, *(v[None] for v in fields))))
    if not np.isfinite(changes).all():
        raise FloatingPointError("Nonfinite gradient comparison")
    print("direct vs current, six mixed training batches, median relative gradient change and cosine",
          *np.median(changes, axis=0), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    jax.config.update("jax_default_matmul_precision", "highest")
    for path in parser.parse_args().runs:
        check(path)
