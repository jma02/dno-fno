"""CPU regressions for training losses, detached rollout targets, and EMA updates."""

import argparse
import ast
import json
from collections.abc import Callable
from importlib import import_module
from itertools import product
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock, patch

import jax
import jax.numpy as jnp
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "models" / "fno-jax"))
sys.path.insert(0, str(REPO_ROOT / "models" / "dno-net"))
sys.path.insert(0, str(REPO_ROOT / "train-jax-10m"))

from losses import relative_l2_loss  # noqa: E402
from dno_net_v2 import CraigSulemDNO  # noqa: E402
from mode_balanced_regularizer import compute_mode_balanced_loss  # noqa: E402
from solver.gen_data.pipeline.dno_target import compute_dno_target  # noqa: E402
from solver.gen_data.pipeline.types import PhysicalFamilyId  # noqa: E402
from translation_tangent_regularizer import (  # noqa: E402
    compute_phase_mechanism_loss,
    compute_translation_tangent_loss,
)

jax.config.update("jax_enable_x64", True)
trainer = import_module("1d_dno_fno_jax_ema_grad")


def trainer_function(name: str) -> ast.FunctionDef:
    source = ast.parse((REPO_ROOT / "train-jax-10m/1d_dno_fno_jax_ema_grad.py").read_text())
    return next(node for node in ast.walk(source)
                if isinstance(node, ast.FunctionDef) and node.name == name)


def trainer_loss(data_k_max: float = np.inf, domain_length: float = 2 * np.pi) -> Callable[..., Any]:
    # Exercise the trainer's data arithmetic without constructing a neural model.
    component = trainer_function("compute_loss_components")
    assignments = {node.targets[0].id: i for i, node in enumerate(component.body)
                   if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    function = ast.parse(
        "def losses(predictions: jax.Array, batch_targets: jax.Array, "
        "baseline: jax.Array, family: jax.Array) -> tuple: pass"
    ).body[0]
    assert isinstance(function, ast.FunctionDef)
    function.body = ast.parse(
        "k_rfft_jax = (2 * jnp.pi / domain_length) * jnp.arange(predictions.shape[1] // 2 + 1)"
    ).body + component.body[assignments["pred_hat"]:assignments["h_phys"]]
    function.body += ast.parse("return data_loss, (full_l2_loss, family_metrics)").body
    namespace: dict[str, Any] = {
        "jax": jax, "jnp": jnp, "args": SimpleNamespace(data_k_max=data_k_max),
        "PhysicalFamilyId": PhysicalFamilyId, "collect_family_metrics": True, "domain_length": domain_length,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])),
                 "trainer_data_loss", "exec"), namespace)
    return namespace["losses"]


def test_exact_fit_and_mixed_batches_have_finite_gradients() -> None:
    differentiate = jax.value_and_grad(relative_l2_loss, argnums=(0, 1))
    for dtype in (jnp.float32, jnp.float64):
        target = jnp.arange(48, dtype=dtype).reshape(3, 16, 1).at[2].set(0)
        for evaluate in (differentiate, jax.jit(differentiate)):
            loss, gradients = evaluate(target, target)
            assert loss == 0.0
            assert loss.dtype == jnp.float64
            for gradient in gradients:
                np.testing.assert_array_equal(gradient, jnp.zeros_like(target))

            prediction = target.at[1].multiply(1.001)
            loss, gradients = evaluate(prediction, target)
            assert loss > 0.0
            for gradient in gradients:
                assert bool(jnp.all(jnp.isfinite(gradient)))
                np.testing.assert_array_equal(gradient[jnp.array([0, 2])], 0.0)
                assert bool(jnp.any(gradient[1] != 0.0))

            assert jnp.isnan(evaluate(target.at[0, 0, 0].set(jnp.nan), target)[0])
            assert not jnp.isfinite(
                evaluate(target.at[0, 0, 0].set(jnp.inf), target)[0]
            )


def test_target_normalization_matches_unweighted_relative_l2() -> None:
    losses = trainer_loss()
    evaluate = jax.jit(jax.value_and_grad(losses, argnums=(0, 2), has_aux=True))
    ordinary = jax.jit(jax.value_and_grad(relative_l2_loss))
    family = jnp.array([1, 2, 3, 4])
    for dtype in (jnp.float32, jnp.float64):
        x = jnp.arange(512, dtype=dtype) * (2 * jnp.pi / 512)
        target = jnp.arange(1, 5, dtype=dtype)[:, None, None] * jnp.sin(x)[None, :, None]
        # The full-spectrum metric includes modes above the configured data cutoff.
        prediction = target + 0.01 * jnp.cos(160 * x)[None, :, None]
        for scale in (0.0, 1e-14, 1.0):
            for pred in (scale * target, scale * prediction):
                truth = scale * target
                (value, (full, _)), gradients = evaluate(pred, truth, 0.7 * truth, family)
                expected, expected_gradient = ordinary(pred, truth)
                np.testing.assert_array_equal(value, expected)
                np.testing.assert_array_equal(full, expected)
                np.testing.assert_array_equal(gradients[0], expected_gradient)
                assert bool(jnp.isfinite(value) & jnp.all(jnp.isfinite(gradients[0])))
                for gradient in gradients[1:]:
                    np.testing.assert_array_equal(gradient, 0)


def test_retained_band_normalizers_gradients_and_full_metrics() -> None:
    nx = 64
    phase = jnp.arange(nx, dtype=jnp.float64) * (2 * jnp.pi / nx)
    amplitude = jnp.arange(1, 5, dtype=jnp.float64)[:, None, None]
    target = amplitude * (jnp.sin(4 * phase) + 0.8 * jnp.cos(20 * phase))[None, :, None]
    prediction = target + amplitude * (0.1 * jnp.cos(6 * phase) + 0.3 * jnp.cos(22 * phase))[None, :, None]
    baseline = 0.7 * target + 5 * jnp.cos(20 * phase)[None, :, None]
    family = jnp.arange(1, 5)
    # L=4pi: cutoff k=3 retains mode6, not just mode3.
    mask = (jnp.arange(nx // 2 + 1) <= 6)[None, :, None]
    projected = tuple(jnp.fft.irfft(jnp.where(mask, jnp.fft.rfft(value, axis=1), 0.0), n=nx, axis=1)
                      for value in (prediction, target, baseline))
    selected = trainer_loss(data_k_max=3.0, domain_length=4 * np.pi)
    full = trainer_loss()
    (actual, (full_l2, metrics)), gradients = jax.jit(jax.value_and_grad(
        selected, argnums=(0, 2), has_aux=True,
    ))(prediction, target, baseline, family)
    expected, (_, band_metrics) = full(projected[0], projected[1], projected[2], family)
    _, (expected_full_l2, full_metrics) = full(prediction, target, baseline, family)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)
    np.testing.assert_allclose(full_l2, expected_full_l2, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(metrics).reshape(4, 5)[:, :4],
                               np.asarray(full_metrics).reshape(4, 5)[:, :4], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(metrics).reshape(4, 5)[:, 4],
                               np.asarray(band_metrics).reshape(4, 5)[:, 4], rtol=1e-12)
    gradient_hat = jnp.fft.rfft(gradients[0], axis=1)
    np.testing.assert_allclose(gradient_hat[:, 7:], 0.0, atol=1e-12)
    assert float(jnp.linalg.norm(gradient_hat[:, 6])) > 0.01
    for gradient in gradients[1:]:
        np.testing.assert_array_equal(gradient, 0.0)


def test_retained_band_zero_error_has_finite_zero_gradients() -> None:
    family = jnp.arange(1, 5)
    for dtype in (jnp.float32, jnp.float64):
        evaluate = jax.jit(jax.value_and_grad(trainer_loss(data_k_max=8.0), has_aux=True))
        target = jnp.ones((4, 64, 1), dtype=dtype)
        high = jnp.tile(jnp.array([1, 0, -1, 0], dtype=dtype), 16)[None, :, None]
        for prediction, truth in ((target + 0.125 * high, target), (target, target), (0 * target, 0 * target)):
            (loss, (full_l2, _)), gradient = evaluate(prediction, truth, truth, family)
            assert loss == 0 and bool(jnp.all(jnp.isfinite(gradient)))
            np.testing.assert_array_equal(gradient, 0.0)
            assert full_l2 > 0 if bool(jnp.any(prediction != truth)) else full_l2 == 0


def test_family_metrics_recombine_uneven_counts_and_isolate_nan() -> None:
    losses = jax.jit(trainer_loss())
    family = jnp.array([1, 1, 1, 2, 2, 2, 3, 3, 4, 1, 2, 4])
    errors = jnp.array([0.0, 0.125, 0.25, 0.5, 0.125, 0.0, 0.25, 0.5, 0.125, 0.5, 0.25, 0.0])
    target = jnp.broadcast_to(jnp.arange(16, dtype=jnp.float64)[None, :, None], (12, 16, 1))
    baseline = 0.75 * target
    prediction = (1 + errors[:, None, None]) * target
    data_loss, (_, flat) = losses(prediction, target, baseline, family)
    metrics = np.asarray(flat).reshape(-1, 5)
    for i, family_id in enumerate(PhysicalFamilyId):
        selected = np.asarray(family == family_id)
        expected = np.array([
            selected.mean(), np.asarray(errors)[selected].sum() / len(family),
            np.asarray(errors)[selected].sum() / len(family) / np.hypot(0.25, 1e-6),
            np.sum(np.asarray(errors)[selected] < 0.25) / len(family),
            np.asarray(errors)[selected].sum() / len(family),
        ])
        np.testing.assert_allclose(metrics[i], expected, rtol=1e-12)
    np.testing.assert_allclose(metrics[:, 4].sum(), data_loss)

    # Extract the actual host epoch reduction, including sample counts and data shares.
    path = REPO_ROOT / "train-jax-10m" / "1d_dno_fno_jax_ema_grad.py"
    reduction = trainer_function("evaluate_validation")
    start = next(index for index, node in enumerate(reduction.body)
                 if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                 and node.targets[0].id == "family_totals")
    function = ast.parse(
        "def aggregate(losses: np.ndarray, val_batch_sizes: list[int]) "
        "-> dict[str, float]: metrics = {}"
    ).body[0]
    assert isinstance(function, ast.FunctionDef)
    function.body += reduction.body[start:]
    namespace: dict[str, Any] = {"np": np, "PhysicalFamilyId": PhysicalFamilyId}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), str(path), "exec"), namespace)
    aggregate = namespace["aggregate"]
    full_record = aggregate(np.concatenate((np.zeros(7), metrics.ravel()))[None, :], [12])
    for family_id in PhysicalFamilyId:
        selected_errors = np.asarray(errors)[np.asarray(family == family_id)]
        prefix = f"val_{family_id.name.lower()}"
        expected_record = {
            f"{prefix}_l2_loss": selected_errors.mean(),
            f"{prefix}_baseline_ratio_floored": selected_errors.mean() / np.hypot(0.25, 1e-6),
            f"{prefix}_baseline_win_fraction": np.mean(selected_errors < 0.25),
            f"{prefix}_data_loss_share": selected_errors.sum() / np.asarray(errors).sum(),
        }
        np.testing.assert_allclose([full_record[key] for key in expected_record],
                                   list(expected_record.values()), rtol=1e-12)
    for partitions in (((0, 8), (8, 12)), ((0, 7), (7, 12)), ((0, 4), (4, 8), (8, 10), (10, 12))):
        rows, sizes = [], []
        for start, end in partitions:
            _, (_, values) = losses(prediction[start:end], target[start:end], baseline[start:end], family[start:end])
            rows.append(np.concatenate((np.zeros(7), np.asarray(values))))
            sizes.append(end - start)
        record = aggregate(np.stack(rows), sizes)
        assert record.keys() == full_record.keys()
        np.testing.assert_allclose(list(record.values()), list(full_record.values()), rtol=1e-12)
        if len(rows) == 4:
            # Equal-sized device shards are pmean'ed before weighting the uneven 8/4 batches.
            sharded = aggregate(np.stack((np.mean(rows[:2], axis=0), np.mean(rows[2:], axis=0))), [8, 4])
            np.testing.assert_allclose(list(sharded.values()), list(full_record.values()), rtol=1e-12)
    np.testing.assert_allclose(sum(value for key, value in full_record.items()
                                  if key.endswith("data_loss_share")), 1.0)
    failed_loss, (_, failed) = losses(prediction.at[0, 0, 0].set(jnp.nan), target, baseline, family)
    failed_metrics = np.asarray(failed).reshape(-1, 5)
    assert jnp.isnan(failed_loss)
    assert np.isnan(failed_metrics[0, [1, 2, 4]]).all()
    np.testing.assert_array_equal(failed_metrics[1:], metrics[1:])


def test_tangent_loss_uses_physical_fields_and_selected_row_counts() -> None:
    nx = 32
    x = jnp.arange(nx) * (2 * jnp.pi / nx)
    amplitude = jnp.arange(1, 7)[:, None] / 6
    eta = amplitude * (jnp.cos(x) + 0.3 * jnp.cos(5 * x))
    xi = amplitude * (0.4 * jnp.sin(x) + 0.2 * jnp.cos(5 * x))
    target = amplitude * (0.2 * jnp.cos(x) + 0.3 * jnp.sin(5 * x))
    prediction = target + amplitude * (0.03 * jnp.sin(x) + 0.2 * jnp.cos(5 * x))
    depth = jnp.array([8.0, 0.5, 2.0, 12.0, 0.4, 1.0])
    family = jnp.array([2, 1, 1, 2, 2, 1])
    config = trainer.build_parser().parse_args(["--dataset", "unused", "--norm", "scale"])
    config.translation_tangent_weight = 0.3

    def apply_model(
        variables: dict[str, jax.Array], inputs: jax.Array, depth: jax.Array,
        *, return_baseline: bool,
    ) -> tuple[jax.Array, jax.Array]:
        prediction = variables["params"][..., None] / 4
        return prediction, jnp.zeros_like(prediction)

    component, _ = trainer.build_loss_functions(
        config, apply_model, nx, 8 * np.pi,
        {"feature_absmax": [2.0, 3.0], "target_absmax": 4.0}, jnp.float64, 2,
    )
    losses = jax.vmap(component, axis_name="batch")
    fields = tuple(field.reshape((2, 3) + field.shape[1:])
                   for field in (eta, xi, target, jnp.log(depth)[:, None], family))
    predictions = prediction.reshape(2, 3, nx)
    data, _, tangent, _, fraction, full, _ = losses(predictions, *fields)
    expected, count = compute_translation_tangent_loss(
        eta, prediction, target, jnp.minimum(depth, 5), jnp.fft.fftfreq(nx) * nx / 4,
        sample_mask=family == PhysicalFamilyId.TANAKA,
    )
    assert count == 3
    np.testing.assert_array_equal(data, full)
    np.testing.assert_allclose(fraction, [1 / 3, 2 / 3])
    np.testing.assert_allclose(jnp.mean(tangent), expected, rtol=1e-11)
    derivative = jax.grad(lambda p: jnp.mean(losses(p, *fields)[2]))(predictions).reshape(6, nx)
    np.testing.assert_array_equal(derivative[family != 2], 0)
    assert bool(jnp.all(jnp.linalg.norm(derivative[family == 2], axis=-1) > 0))
    value, gradient = jax.jit(jax.value_and_grad(lambda p: jnp.mean(
        losses(p, *fields)[0] + config.translation_tangent_weight * losses(p, *fields)[2],
    )))(target.reshape(2, 3, nx))
    np.testing.assert_allclose(value, 0, atol=1e-14)
    np.testing.assert_allclose(gradient, 0, atol=1e-8)


def test_momentum_loss_is_universal_and_applies_to_rollout_rows() -> None:
    nx, size = 32, 8
    x = jnp.arange(nx) * (2 * jnp.pi / nx)
    amplitude = jnp.arange(1, size + 1)[:, None] / size
    eta = amplitude * (0.03 * jnp.cos(x) + 0.01 * jnp.sin(2 * x))
    xi = amplitude * (0.02 * jnp.sin(x) + 0.01 * jnp.cos(3 * x))
    target = amplitude * (0.04 * jnp.sin(x) + 0.01 * jnp.cos(2 * x))
    depth = jnp.log(jnp.linspace(0.2, 8.0, size))[:, None]
    family = jnp.array([1, 2, 3, 4, 1, 2, 3, 4])
    config = trainer.build_parser().parse_args(["--dataset", "unused", "--norm", "scale"])
    config.phase_mechanism_weight = 0.03
    config.rollout_training_weight, config.rollout_training_ramp_epochs = 0.7, 0

    def apply_model(
        variables: dict[str, jax.Array], inputs: jax.Array, depth: jax.Array,
        *, return_baseline: bool,
    ) -> tuple[jax.Array, jax.Array]:
        prediction = variables["params"][:, None, None] * jnp.sum(inputs, axis=-1, keepdims=True)
        return prediction, jnp.zeros_like(prediction)

    component, _ = trainer.build_loss_functions(
        config, apply_model, nx, 2 * np.pi,
        {"feature_absmax": [1.0, 1.0], "target_absmax": 1.0}, jnp.float64, 1,
    )
    params = jnp.linspace(0.4, 0.9, size)
    fields = (eta, xi, target, depth, family)
    values = component(params, *fields)
    expected, count = compute_phase_mechanism_loss(
        eta, xi, params[:, None] * (eta + xi), target, jnp.fft.fftfreq(nx) * nx, horizon=200.0,
    )
    np.testing.assert_allclose(values[3], expected * count / size, rtol=1e-12)
    gradient = jax.grad(lambda p: component(p, *fields)[3])(params)
    assert bool(jnp.all(jnp.abs(gradient) > 1e-8))
    relabeled = fields[:-1] + (jnp.full_like(family, 99),)
    np.testing.assert_array_equal(component(params, *relabeled)[:6], values[:6])
    np.testing.assert_array_equal(jax.grad(lambda p: component(p, *relabeled)[3])(params), gradient)
    generated = (1.5 * eta, 1.2 * xi, 0.8 * target, depth, family)
    namespace: dict[str, Any] = {
        "jax": jax, "jnp": jnp, "FlatParams": Any, "args": config, "training_dtype": jnp.float64,
        "compute_loss_components": component, "current_state": SimpleNamespace(step=100),
        "eta": eta, "xi": xi, "gxi": target, "batch_depth": depth, "family": family,
        "rollout_batch": (True, depth, family, *generated[:3], jnp.float32(1.0)),
    }
    exec(compile(ast.Module(body=[trainer_function("compute_training_loss")], type_ignores=[]),
                 "momentum_rollout_loss", "exec"), namespace)
    (actual, metrics), actual_gradient = jax.value_and_grad(namespace["compute_training_loss"], has_aux=True)(params)
    expected_value, expected_gradient = jax.value_and_grad(lambda p: sum(
        weight * (losses[0] + config.phase_mechanism_weight * losses[3])
        for weight, losses in ((1.0, component(p, *fields)),
                               (config.rollout_training_weight, component(p, *generated)))
    ))(params)
    np.testing.assert_allclose(actual, expected_value, rtol=1e-12)
    np.testing.assert_allclose(actual_gradient, expected_gradient, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(metrics["rollout_phase_mechanism_loss"], component(params, *generated)[3], rtol=1e-12)


def test_packed_branches_preserve_native_values_and_gradients() -> None:
    nx, branches = 32, 2
    inputs = 0.05 * jax.random.normal(jax.random.PRNGKey(41), (2, nx, 2), dtype=jnp.float32)
    depth = jnp.log(jnp.asarray([[0.8], [8.0]], dtype=jnp.float32))
    probe = jax.random.normal(jax.random.PRNGKey(42), (2, nx, 1), dtype=jnp.float32)
    for nested in (0, 1, 2):
        model = CraigSulemDNO(
            width=8, n_blocks=2, nested_blocks=nested, latent=branches, mult_hidden=4,
            surface_context_width=2, surface_feature_scales=(0.3, 0.1, 0.04, 0.7, 2.0, 0.5, 0.3),
            eta_scale=0.13, xi_scale=0.08, target_scale=0.12,
        )
        params = cast(dict[str, Any], model.init(jax.random.PRNGKey(3), inputs, depth)["params"])
        for index in range(2):
            group = params[f"cs_block_{index}"]
            if index < 2 - nested:
                shape = group["phi_proj"]["kernel"].shape
                group["phi_proj"]["kernel"] = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) * 0.02 - 0.07
            else:
                group["gamma"] = jnp.linspace(0.2, -0.3, branches, dtype=jnp.float32)
        packed_apply = trainer.build_apply_model(
            argparse.Namespace(model="cs_dno", n_blocks=2, cs_nested_blocks=nested,
                               latent=branches, cs_mult_hidden=4), model, nx, float(model.domain_length),
        )
        native = cast(tuple[jax.Array, jax.Array],
                      model.apply({"params": params}, inputs, depth, return_baseline=True))
        packed = jax.jit(packed_apply, static_argnames="return_baseline")(
            {"params": params}, inputs, depth, return_baseline=True,
        )
        for actual, expected in zip(packed, native, strict=True):
            np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=2e-7)

        def objective(parameters: dict[str, Any], values: jax.Array, log_depth: jax.Array,
                      *, packed: bool) -> jax.Array:
            apply = packed_apply if packed else model.apply
            return jnp.sum(cast(jax.Array, apply({"params": parameters}, values, log_depth)) * probe)

        differentiate = jax.jit(jax.value_and_grad(objective, argnums=(0, 1, 2)), static_argnames="packed")
        expected_value, expected_grad = differentiate(params, inputs, depth, packed=False)
        actual_value, actual_grad = differentiate(params, inputs, depth, packed=True)
        np.testing.assert_allclose(actual_value, expected_value, rtol=3e-6, atol=2e-7)
        for actual, expected in zip(jax.tree.leaves(actual_grad), jax.tree.leaves(expected_grad), strict=True):
            assert actual.dtype == expected.dtype
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-7)
            assert bool(jnp.all(jnp.isfinite(actual)))
        for index in range(2 - nested, 2):
            for part in ("gamma", "m_inner", "m_shared"):
                assert sum(float(jnp.linalg.norm(value)) for value in jax.tree.leaves(
                    actual_grad[0][f"cs_block_{index}"][part],
                )) > 0


def test_adam_moment_options_preserve_both_emas() -> None:
    import optax
    from checkpoint_util import WeightEMATrainState

    main = trainer_function("main")
    options: list[ast.stmt] = [node for node in ast.walk(trainer_function("build_parser")) if isinstance(node, ast.Expr)
                              and isinstance(node.value, ast.Call) and node.value.args
                              and isinstance(node.value.args[0], ast.Constant)
                              and node.value.args[0].value in ("--adam_b1", "--adam_b2")]
    parser = argparse.ArgumentParser(add_help=False)
    params = {"kernel": jnp.array([0.0, 0.1], dtype=jnp.float32)}
    schedule = optax.constant_schedule(6e-5)
    namespace: dict[str, Any] = {"parser": parser, "optax": optax, "jax": jax,
                                 "params": params, "lr_schedule": schedule}
    exec(compile(ast.Module(body=options, type_ignores=[]), "adam_options", "exec"), namespace)
    optimizer = next(node for node in main.body if isinstance(node, ast.Assign)
                     and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "optimizer")
    configure = compile(ast.Module(body=[optimizer], type_ignores=[]), "adam_optimizer", "exec")
    states = []
    for arguments, b1, b2 in (([], 0.9, 0.999), (["--adam_b1", "0.5"], 0.5, 0.999),
                              (["--adam_b2", "0.99"], 0.9, 0.99)):
        config = parser.parse_args(arguments)
        assert (config.adam_b1, config.adam_b2) == (b1, b2)
        config.gradient_ema_decay, config.weight_decay = 0.5, 1e-4
        namespace["args"] = config
        exec(configure, namespace)
        states.append(WeightEMATrainState.create(
            apply_fn=Mock(), params=params, tx=namespace["optimizer"], weight_ema_params=params,
            weight_ema_decay=0.995, weight_ema_start_step=1,
        ))
    old_optimizer = optax.chain(optax.ema(0.5, debias=True), optax.adamw(schedule, weight_decay=1e-4))
    old_params, old_state = params, old_optimizer.init(params)
    gradient_ema = optax.ema(0.5, debias=True)
    gradient_state = gradient_ema.init(params)
    update = jax.jit(lambda state, grads: state.apply_gradients(grads=grads))
    for step, values in enumerate(((0.0, 0.0), (1.0, -2.0), (-2.0, 0.5), (0.1, -0.3)), start=1):
        grads = {"kernel": jnp.array(values, dtype=jnp.float32)}
        previous = states
        states = [update(state, grads) for state in states]
        _, gradient_state = gradient_ema.update(grads, gradient_state)
        old_updates, old_state = old_optimizer.update(grads, old_state, old_params)
        old_params = optax.apply_updates(old_params, old_updates)
        for actual, expected in zip(jax.tree.leaves((states[0].params, states[0].opt_state)),
                                    jax.tree.leaves((old_params, old_state)), strict=True):
            np.testing.assert_array_equal(actual, expected)
        for current, prior in zip(states, previous, strict=True):
            assert int(current.step) == step
            for actual, expected in zip(jax.tree.leaves(current.opt_state[0]),
                                        jax.tree.leaves(gradient_state), strict=True):
                np.testing.assert_array_equal(actual, expected)
            expected_shadow = (params if step == 1 else current.params if step == 2 else
                               optax.incremental_update(current.params, prior.weight_ema_params, 0.005))
            for actual, expected in zip(jax.tree.leaves(current.weight_ema_params),
                                        jax.tree.leaves(expected_shadow), strict=True):
                np.testing.assert_allclose(actual, expected, rtol=1e-7, atol=1e-12)
        adam_default, adam_b1_trial, adam_b2_trial = (state.opt_state[1][0] for state in states)
        np.testing.assert_array_equal(adam_default.nu["kernel"], adam_b1_trial.nu["kernel"])
        np.testing.assert_array_equal(adam_default.mu["kernel"], adam_b2_trial.mu["kernel"])
        assert int(adam_default.count) == int(adam_b1_trial.count) == int(adam_b2_trial.count) == step
        if step > 1:
            assert not np.array_equal(adam_default.mu["kernel"], adam_b1_trial.mu["kernel"])
            assert not np.array_equal(adam_default.nu["kernel"], adam_b2_trial.nu["kernel"])
    for trial in states[1:]:
        assert not np.array_equal(states[0].params["kernel"], trial.params["kernel"])


def test_rollout_weight_ramp_scales_only_scheduled_student_loss() -> None:
    scheduled = next(node for node in ast.walk(trainer_function("train_step"))
                     if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
                     and node.targets[0].id == "rollout_scheduled")
    function = ast.parse(
        "def evaluate(current_params: jax.Array, step: int, enabled: bool, "
        "eta: jax.Array, xi: jax.Array, gxi: jax.Array, batch_depth: jax.Array, "
        "family: jax.Array) -> tuple:\n"
        "    current_state = SimpleNamespace(step=step)"
    ).body[0]
    assert isinstance(function, ast.FunctionDef)
    function.body += [scheduled]
    function.body += ast.parse(
        "rollout_batch = (rollout_scheduled, batch_depth, family, 3 * eta, 2 * xi, 1.5 * gxi, "
        "jnp.float32(rollout_scheduled)) if enabled else None"
    ).body
    function.body += [trainer_function("compute_training_loss")]
    function.body += ast.parse("return compute_training_loss(current_params)").body
    config = SimpleNamespace(
        rollout_training_weight=0.75, rollout_training_start_epoch=60,
        rollout_training_ramp_epochs=5, rollout_training_interval=16,
        data_k_max=128.0, mode_balanced_weight=6.0, mode_balanced_warmup_steps=4000,
        translation_tangent_weight=10.0, hadamard_weight=0.0, phase_mechanism_weight=0.0,
    )
    nx = 32
    x = jnp.arange(nx, dtype=jnp.float64) * (2 * jnp.pi / nx)
    amplitude = jnp.arange(1, 9)[:, None] / 8
    eta = amplitude * (jnp.cos(x) + 0.2 * jnp.cos(3 * x))
    xi = amplitude * (jnp.sin(x) + 0.1 * jnp.cos(3 * x))
    target = amplitude * (0.2 * jnp.cos(x) + 0.1 * jnp.sin(3 * x))
    depth = jnp.linspace(0.3, 3.0, 8)
    family = jnp.array([1, 3, 4, 1, 2, 2, 2, 4])  # First shard has no Tanaka rows.
    k = jnp.fft.fftfreq(nx) * nx

    def apply_model(
        variables: dict[str, jax.Array], inputs: jax.Array, depth: jax.Array,
        *, return_baseline: bool,
    ) -> tuple[jax.Array, jax.Array]:
        prediction = variables["params"] * jnp.sum(inputs, axis=-1, keepdims=True) / 4
        return prediction, jnp.zeros_like(prediction)

    def expected_components(params: jax.Array, scale: float) -> jax.Array:
        e, z, truth = scale * eta, (scale + 1) / 2 * xi, (scale + 3) / 4 * target
        prediction = params * (e / 2 + z / 3)
        return jnp.stack((
            relative_l2_loss(prediction[..., None] / 4, truth[..., None] / 4),
            compute_mode_balanced_loss(e, prediction, truth, depth, jnp.arange(nx // 2 + 1)),
            compute_translation_tangent_loss(e, prediction, truth, depth, k, sample_mask=family == 2)[0],
        ))

    namespace: dict[str, Any] = {
        "jax": jax, "jnp": jnp, "FlatParams": Any, "SimpleNamespace": SimpleNamespace, "cast": cast,
        "args": config, "train_steps_per_epoch": 32, "training_dtype": jnp.float64,
        "PhysicalFamilyId": PhysicalFamilyId,
        "norm_inputs_jax": lambda eta, xi: jnp.stack((eta / 2, xi / 3), axis=-1),
        "norm_targets_jax": lambda target: target[..., None] / 4,
        "denorm_targets_jax": lambda target: target * 4,
        "apply_model": apply_model, "log_h_max": np.log(5.0),
        "k_grid_jax": k, "k_rfft_jax": jnp.arange(nx // 2 + 1),
        "compute_mode_balanced_loss": compute_mode_balanced_loss,
        "compute_translation_tangent_loss": compute_translation_tangent_loss,
    }
    module = ast.Module(body=[trainer_function("compute_loss_components"), function], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), "trainer_ramp", "exec"), namespace)
    params = jnp.float64(0.7)
    assert not np.allclose(expected_components(params, 1.0), expected_components(params, 3.0))
    assert bool(jnp.all(jnp.abs(jax.jacfwd(expected_components)(params, 3.0)) > 1e-5))
    for shards, ramp in product((1, 2), (5, 0, 0.25)):
        config.rollout_training_ramp_epochs = ramp
        config.rollout_training_start_epoch = 60
        fields = tuple(field.reshape((shards, 8 // shards) + field.shape[1:])
                       for field in (eta, xi, target, jnp.log(depth)[:, None], family))
        mapped = jax.vmap(namespace["evaluate"], in_axes=(None, None, None, 0, 0, 0, 0, 0), axis_name="batch")
        differentiate = jax.value_and_grad(
            lambda p, step, enabled: jax.tree.map(jnp.mean, mapped(p, step, enabled, *fields)),
            has_aux=True,
        )
        for evaluate in (differentiate, jax.jit(differentiate, static_argnums=2)):
            for step, active in (
                (59 * 32 - 16, False), (59 * 32, True),
                (59 * 32 + 16, True), (61 * 32 + 16, True),
                (64 * 32, True), (70 * 32, True), (64 * 32 + 1, False),
            ):
                (loss, metrics), gradient = evaluate(params, step, True)
                weight = 0.75 * float(active) * (1.0 if ramp == 0 else np.clip((step - 59 * 32) / (ramp * 32), 0, 1))
                coefficients = jnp.array([1.0, 6.0 * min(step / 4000, 1), 10.0])
                expected, expected_gradient = jax.value_and_grad(
                    lambda p: coefficients @ (expected_components(p, 1.0)
                                              + weight * expected_components(p, 3.0)),
                )(params)
                np.testing.assert_allclose((loss, gradient), (expected, expected_gradient), rtol=1e-10)
                np.testing.assert_allclose(metrics["rollout_weight"], weight, rtol=1e-7)
                assert metrics["rollout_active"] == active
                np.testing.assert_allclose([
                    metrics["rollout_data_loss"], metrics["rollout_mode_balanced_loss"],
                    metrics["rollout_translation_tangent_loss"],
                ], float(active) * expected_components(params, 3.0), rtol=1e-10)
                np.testing.assert_allclose([
                    metrics["train_data_loss"], metrics["mode_balanced_loss"],
                    metrics["translation_tangent_loss"],
                ], expected_components(params, 1.0), rtol=1e-10)
            (loss, metrics), gradient = evaluate(params, 64 * 32, False)
            coefficients = jnp.array([1.0, 6.0 * 64 * 32 / 4000, 10.0])
            expected = jax.value_and_grad(lambda p: coefficients @ expected_components(p, 1.0))(params)
            np.testing.assert_allclose((loss, gradient), expected, rtol=1e-10)
            assert not any(key.startswith("rollout_") for key in metrics)
        if ramp == 0:
            config.rollout_training_start_epoch = 1
            (loss, metrics), gradient = differentiate(params, 0, True)
            coefficients = jnp.array([1.0, 0.0, 10.0])
            expected = jax.value_and_grad(
                lambda p: coefficients @ (expected_components(p, 1.0)
                                          + 0.75 * expected_components(p, 3.0)),
            )(params)
            np.testing.assert_allclose((loss, gradient), expected, rtol=1e-10)
            assert metrics["rollout_active"] == 1 and metrics["rollout_weight"] == 0.75


def test_rollout_teacher_schedule_detachment_projection_and_rejection() -> None:
    from solver.solvers import time_integrator as ti

    component = trainer_function("train_step")
    prelude_end = next(i for i, node in enumerate(component.body) if isinstance(node, ast.FunctionDef))
    function = ast.parse(
        "def prepare(params: jax.Array, step: int, eta: jax.Array, xi: jax.Array, "
        "gxi: jax.Array, batch_depth: jax.Array, family: jax.Array) -> tuple:\n"
        "    current_state = SimpleNamespace(params=params, step=step)"
    ).body[0]
    assert isinstance(function, ast.FunctionDef)
    function.body += component.body[:prelude_end]
    function.body += ast.parse(
        "return *rollout_batch[3:7], rollout_scheduled"
    ).body
    nx, size = 512, 4
    x = jnp.arange(nx, dtype=jnp.float64) * (2 * jnp.pi / nx)
    amplitude = jnp.arange(1, size + 1)[:, None]
    eta = (0.02 + amplitude * 0.0002 * jnp.cos(2 * x)).astype(jnp.float32)
    xi = (0.01 + amplitude * 0.003 * jnp.sin(x)).astype(jnp.float32)
    target = (0.2 * xi).astype(jnp.float32)
    depth = jnp.log(jnp.array([8.0, 0.3, 0.6, 1.0]))[:, None].astype(jnp.float32)
    family = jnp.arange(1, size + 1)
    fields = (eta, xi, target, depth, family)
    config = SimpleNamespace(
        rollout_training_weight=1.0, rollout_training_start_epoch=60,
        rollout_training_interval=16, rollout_training_microbatch=size,
        rollout_training_steps=4, poison=False, poison_target=np.nan,
    )

    def apply_model(variables: dict[str, jax.Array], inputs: jax.Array, depth: jax.Array) -> jax.Array:
        return variables["params"] * (inputs[..., :1] + inputs[..., 1:])

    def rollout(
        initial: ti.State, times: jax.Array, params: ti.SolverParams,
        predict: Callable[[jax.Array, jax.Array], jax.Array], *, substeps: int,
    ) -> dict[str, jax.Array]:
        assert substeps == 4
        velocity = predict(initial.eta, initial.xi)
        eta_new = initial.eta + times[-1] * velocity + 0.0001 * jnp.cos(140 * x)
        xi_new = initial.xi - jnp.mean(initial.xi, axis=-1, keepdims=True) + times[-1] * velocity
        xi_new += 0.0001 * jnp.sin(140 * x)
        if config.poison:
            eta_new = eta_new.at[1].set(jnp.nan).at[2].set(-2 * jnp.asarray(params.depth)[2])
        result = {"eta": jnp.stack((initial.eta, eta_new)), "xi": jnp.stack((initial.xi, xi_new))}
        return result

    def teacher(eta: jax.Array, xi: jax.Array, depth: jax.Array, **options: Any) -> tuple[jax.Array, ...]:
        assert options.get("project_output", True)
        assert {key: value for key, value in options.items() if key != "project_output"} == dict(
            nx=nx, length=2 * np.pi, dno_order=6, pad_factor=8, maximum_wavenumber=128.0,
        )
        projected_eta, projected_xi, labels = compute_dno_target(eta, xi, depth, **options)
        if config.poison:
            safe_inputs = jnp.all(jnp.isfinite(eta) & jnp.isfinite(xi) & (eta + depth > 0))
            poison = config.poison_target
            labels = cast(jax.Array, jnp.where(safe_inputs, labels, jnp.nan)).at[3].set(poison)
        return projected_eta, projected_xi, labels

    namespace: dict[str, Any] = {
        "jax": jax, "jnp": jnp, "SimpleNamespace": SimpleNamespace, "args": config,
        "nx": nx, "domain_length": 2 * np.pi, "n_devices": 1, "train_steps_per_epoch": 16,
        "training_dtype": jnp.float32, "apply_model": apply_model, "ti": ti, "cast": cast,
        "norm_inputs_jax": lambda eta, xi: jnp.stack((eta / 2, xi / 3), axis=-1),
        "denorm_targets_jax": lambda prediction: prediction * 4,
        "rollout_surrogate": rollout, "compute_dno_target": teacher,
    }
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), "trainer_rollout", "exec"), namespace)
    prepare = namespace["prepare"]
    params, active_step = jnp.float32(0.7), 59 * 16
    for step in (active_step - 16, active_step - 1, active_step + 1):
        result = prepare(params, step, *fields)
        for actual, original in zip(result[:3], fields[:3]):
            np.testing.assert_array_equal(actual, original)
        assert result[3] == 0 and not result[4]
    result = prepare(params, active_step, *fields)
    assert result[3] == 1 and result[4]
    raw = rollout(
        ti.State(eta.astype(jnp.float64), xi.astype(jnp.float64)), jnp.array([0.0, 0.04]),
        ti.make_solver_params(nx, 2 * np.pi, jnp.exp(depth.astype(jnp.float64))),
        lambda e, z: 4 * params * (e / 2 + z / 3 - jnp.mean(e / 2 + z / 3, axis=-1, keepdims=True)),
        substeps=4,
    )
    expected = teacher(raw["eta"][-1], raw["xi"][-1], jnp.exp(depth.astype(jnp.float64)),
                       nx=nx, length=2 * np.pi, dno_order=6, pad_factor=8, maximum_wavenumber=128.0,
                       project_output=True)
    for actual, projected in zip(result[:3], expected):
        assert actual.dtype == jnp.float32 and actual.shape == (size, nx)
        np.testing.assert_allclose(actual, projected, rtol=2e-5, atol=2e-8)
        np.testing.assert_allclose(np.fft.rfft(actual.astype(jnp.float64), axis=-1)[:, 129:], 0, atol=2e-7)
    np.testing.assert_allclose(result[0].mean(axis=-1), eta.mean(axis=-1), atol=1e-8)
    clipped = compute_dno_target(result[0], result[1], jnp.minimum(jnp.exp(depth.astype(jnp.float64)), 5),
                                 nx=nx, length=2 * np.pi, dno_order=6, pad_factor=8, maximum_wavenumber=128.0)[2]
    assert np.linalg.norm(np.asarray(result[2][0] - clipped[0])) > 1e-6
    detached_grad = jax.grad(lambda p: sum(jnp.sum(v**2) for v in prepare(p, active_step, *fields)[:3]))(params)
    np.testing.assert_array_equal(detached_grad, 0)

    def student_loss(p: jax.Array) -> jax.Array:
        e, z, labels, _, _ = prepare(p, active_step, *fields)
        prediction = apply_model({"params": p}, jnp.stack((e / 2, z / 3), axis=-1), depth)[..., 0] * 4
        return jnp.mean((prediction - labels) ** 2)

    value, gradient = jax.value_and_grad(student_loss)(params)
    compiled = jax.jit(jax.value_and_grad(student_loss))(params)
    np.testing.assert_allclose(compiled, (value, gradient), rtol=2e-5)
    inputs = result[0] / 2 + result[1] / 3
    expected_gradient = jnp.mean(2 * (4 * params * inputs - result[2]) * 4 * inputs)
    assert jnp.isfinite(value) and jnp.isfinite(gradient) and gradient != 0
    np.testing.assert_allclose(gradient, expected_gradient, rtol=1e-6)
    config.poison = True
    for config.poison_target in (np.nan, 1e40):
        rejected = prepare(params, active_step, *fields)
        assert rejected[3] == 0.25
        for actual, original, clean in zip(rejected[:3], fields[:3], result[:3]):
            np.testing.assert_array_equal(actual[1:], original[1:])
            np.testing.assert_array_equal(actual[:1], clean[:1])
    assert "rollout" not in ast.unparse(trainer_function("eval_step"))
    assert "compute_dno_target" not in ast.unparse(trainer_function("eval_step"))


def test_lbfgs_rejected_trials_cannot_update_parameters_or_weight_ema() -> None:
    refinement = import_module("finetune_lbfgs")
    for mode, maxls in (("value", 8), ("gradient", 8), ("raise", 8), ("all", 8), ("value", 1)):
        initial = np.array([0.0])
        accepted, shadow = initial.copy(), initial.copy()
        values: list[float] = []
        counts: list[int] = []

        def objective(vector: np.ndarray) -> tuple[float, np.ndarray]:
            value, gradient = float((vector[0] - 0.1)**2), 2 * (vector - 0.1)
            invalid = vector[0] != 0 if mode == "all" else abs(vector[0]) >= 0.25
            if invalid:
                if mode == "raise":
                    raise FloatingPointError("Non-finite L-BFGS objective/gradient")
                if mode == "gradient":
                    gradient[:] = np.nan
                else:
                    value = np.nan
            return value, gradient

        def accept(vector: np.ndarray, value: float, evaluations: int) -> None:
            nonlocal accepted, shadow
            accepted = vector.copy()
            shadow = 0.995 * shadow + 0.005 * vector
            values.append(value)
            counts.append(evaluations)

        result = refinement.run_lbfgs(
            objective, initial, 0.01, accept, maxiter=20, maxls=maxls, seconds=5,
        )
        assert result["invalid_trials"] > 0
        assert result["evaluations"] <= 1 + 40 * maxls
        np.testing.assert_array_equal(initial, [0.0])
        assert np.all(np.diff([0.01, *values]) < 0)
        assert np.all(np.diff([0, *counts]) > 0)
        if mode == "all" or maxls == 1:
            assert not values and result["termination"].startswith("ABNORMAL")
            np.testing.assert_array_equal(accepted, initial)
            np.testing.assert_array_equal(shadow, initial)
        else:
            assert values[-1] < 1e-12
            np.testing.assert_allclose(accepted, [0.1], atol=1e-8)
            assert shadow[0] > 0

    # Native maxls exhaustion need not call NEW_X. Force that route explicitly,
    # including a stale genuine evaluation and a mismatched callback value.
    for failure in ("invalid", "mismatch", "nondecreasing", "wrong_value"):
        accepted, shadow = np.zeros(1), np.zeros(1)
        values, counts = [], []
        mode = "raise"

        def warn_minimize(
            evaluate: Callable[[np.ndarray], tuple[float, np.ndarray]], initial: np.ndarray,
            *, callback: Callable[[Any], None], **kwargs: Any,
        ) -> Any:
            vector = np.array([0.05])
            value, _ = evaluate(vector)
            callback(SimpleNamespace(x=vector, fun=value))
            vector = np.array([1.0 if failure == "invalid" else 0.0 if failure == "nondecreasing" else 0.075])
            value, _ = evaluate(vector)
            if failure == "mismatch":
                vector = np.array([0.1])
            if failure == "wrong_value":
                value *= 0.5
            callback(SimpleNamespace(x=vector, fun=value))
            raise AssertionError("The invalid NEW_X callback was accepted")

        with patch.object(refinement, "minimize", warn_minimize):
            result = refinement.run_lbfgs(
                objective, np.zeros(1), 0.01, accept, maxiter=20, maxls=8, seconds=5,
            )
        assert "Rejected invalid or nondecreasing" in result["termination"]
        assert len(values) == 1 and counts == [1]
        assert result["evaluations"] == 2
        np.testing.assert_array_equal(accepted, [0.05])
        np.testing.assert_array_equal(shadow, [0.005 * 0.05])


def test_lbfgs_exports_keep_training_epoch_and_distinct_weight_kinds() -> None:
    from finetune_lbfgs import save_iterate
    from solver.evals.model_rollout import LoadedRun, load_run

    options = import_module("1d_dno_fno_jax_ema_grad").build_parser().parse_args(["--dataset", "unused"])
    config = vars(options) | {
        "model": "cs_dno", "norm": "scale", "width": 8, "n_blocks": 1, "latent": 1,
        "cs_n_polys": 1, "cs_mult_hidden": 4, "domain_length": float(2 * np.pi),
        "cs_surface_feature_scales": [1.0] * 5,
        "eta_scale": 0.1, "xi_scale": 0.2, "target_scale": 0.3,
    }
    model = CraigSulemDNO(width=8, surface_feature_scales=(1.0,) * 5, n_blocks=1, latent=1, n_polys=1, mult_hidden=4,
                          eta_scale=0.1, xi_scale=0.2, target_scale=0.3)
    x = jnp.arange(32, dtype=jnp.float32) * jnp.float32(2 * np.pi / 32)
    inputs = jnp.stack((0.1 * jnp.cos(x), 0.2 * jnp.sin(2 * x)), axis=-1)[None]
    depth = jnp.zeros((1, 1), dtype=jnp.float32)
    params = dict(model.init(jax.random.PRNGKey(0), inputs, depth)["params"])
    stats = {"feature_absmax": [0.1, 0.2], "target_absmax": 0.3, "surface_feature_rms": [1.0] * 5}
    source = LoadedRun(model, params, config, stats, "scale", 37)
    with TemporaryDirectory(prefix="dno-lbfgs-checkpoint-") as directory:
        run_dir = Path(directory)
        (run_dir / "config.json").write_text(json.dumps(config))
        for kind, selection, increment in (("raw", "latest", 0.01), ("weight_ema", "weight_ema", 0.02)):
            candidate = jax.tree.map(lambda value: value + jnp.float32(increment), params)
            save_iterate(run_dir, candidate, 3, source, cast(Any, kind))
            restored = load_run(run_dir, checkpoint=cast(Any, selection))
            assert restored.epoch == 37
            assert restored.stats == stats
            metadata = json.loads((run_dir / f"{selection}_ckpt" / "metadata.json").read_text())
            assert metadata["fine_tune_iteration"] == 3
            assert metadata["params_kind"] == kind
            for actual, expected in zip(jax.tree.leaves(restored.params), jax.tree.leaves(candidate)):
                np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(
                restored.model.apply({"params": restored.params}, inputs, depth),
                model.apply({"params": candidate}, inputs, depth),
            )


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"[PASS] {name}", flush=True)
