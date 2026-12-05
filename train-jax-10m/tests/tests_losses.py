"""CPU regressions for the training losses and packed model gradients."""

from collections.abc import Callable
from importlib import import_module
from pathlib import Path
import sys
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "models" / "fno-jax"))
sys.path.insert(0, str(REPO_ROOT / "models" / "dno-net"))
sys.path.insert(0, str(REPO_ROOT / "train-jax-10m"))

from losses import relative_l2_loss  # noqa: E402
from dno_net_v2 import CraigSulemDNO  # noqa: E402
from solver.gen_data.pipeline.types import PhysicalFamilyId  # noqa: E402
from translation_tangent_regularizer import (  # noqa: E402
    compute_phase_mechanism_loss,
    compute_translation_tangent_loss,
)

jax.config.update("jax_enable_x64", True)
trainer = import_module("1d_dno_fno_jax_ema_grad")


def test_spectral_rollout_matches_training_endpoints_and_m6_targets() -> None:
    from solver.evals.model_rollout import rollout_surrogate

    nx, length = 64, 2 * np.pi
    depth = jnp.array([[0.2], [2.0]])
    # The noise excites the Nyquist mode and modes on both sides of the cutoff.
    eta, xi = 0.005 * jax.random.normal(jax.random.key(45), (2, 2, nx), dtype=jnp.float64)
    initial = trainer.ti.State(eta, xi + 0.3)
    times = jnp.array([0.0, 0.1])
    for fraction in (0.25, 1.0):
        params = trainer.ti.make_solver_params(nx, length, depth, filter_fraction=fraction)

        def predict(eta: jax.Array, xi: jax.Array) -> jax.Array:
            return trainer.ti.linear_dno_action(xi, params.g0) + eta * xi

        old = rollout_surrogate(initial, times, params, predict, substeps=10)
        new = trainer.rollout_if_trial(initial, times, params=params, predict_gxi=predict, substeps=10,
                                       carry_spectral=True, half_spectrum=True, local_if=True)
        labels = []
        for run in (old, new):
            eta_end, xi_end = run["eta"][-1], run["xi"][-1]
            labels.append(trainer.compute_dno_target(eta_end, xi_end, depth, nx=nx, length=length,
                          dno_order=6, pad_factor=2, maximum_wavenumber=fraction * nx / 2)[-1])
        for a, b in ((old["eta"], new["eta"]), (old["xi"], new["xi"]), tuple(labels)):
            np.testing.assert_allclose(a, b, rtol=2e-12, atol=2e-14)


def test_float32_fno_training_gradient() -> None:
    """Dataset-free test of the TPU numerical path; runs on CPU in the normal suite."""
    with jax.enable_x64(False), jax.default_matmul_precision("highest"):
        nx = 1024
        config = trainer.build_parser().parse_args(["--dataset", "unused", "--norm", "scale"])
        model = trainer.FNO1d(modes=32, width=16, n_blocks=2, domain_length=2 * np.pi)
        key, inputs_key = jax.random.split(jax.random.key(0))
        fields = jax.random.normal(inputs_key, (2, nx, 3))
        depth = jnp.zeros((2, 1))
        params = model.init(key, fields[..., :2], depth)["params"]
        components, _ = trainer.build_loss_functions(
            config, trainer.build_apply_model(model), nx, model.domain_length,
            {"feature_absmax": [1.0, 1.0], "target_absmax": 1.0}, jnp.float32, 1,
        )

        def objective(params: dict[str, Any], batch: jax.Array) -> jax.Array:
            return components(params, batch[..., 0], batch[..., 1], batch[..., 2], depth, jnp.ones(2, jnp.int32))[0]

        loss, gradients = jax.jit(jax.value_and_grad(objective))(params, fields)
        norm = float(optax.global_norm(gradients))
        assert loss.dtype == jnp.float32 and np.isfinite(float(loss))
        assert np.isfinite(norm) and norm > 0


def trainer_loss(
    nx: int,
    data_k_max: float = np.inf,
    domain_length: float = 2 * np.pi,
    dtype: Any = jnp.float64,
) -> Callable[..., tuple[jax.Array, tuple[jax.Array, tuple[jax.Array, ...]]]]:
    config = trainer.build_parser().parse_args(["--dataset", "unused", "--norm", "scale"])
    config.data_k_max = data_k_max
    component, _ = trainer.build_loss_functions(
        config, lambda variables, *_inputs, **_options: variables["params"],
        nx, domain_length, {"feature_absmax": [1.0, 1.0], "target_absmax": 1.0}, dtype, 1,
    )

    def losses(
        prediction: jax.Array, target: jax.Array, baseline: jax.Array, family: jax.Array,
        row_weight: jax.Array | None = None,
    ) -> tuple[jax.Array, tuple[jax.Array, tuple[jax.Array, ...]]]:
        zeros = jnp.zeros_like(target[..., 0])
        data, *_, full, metrics = component(
            (prediction, baseline), zeros, zeros, target[..., 0], zeros[:, :1], family,
            row_weight=row_weight, collect_family_metrics=True,
        )
        return data, (full, metrics)

    return losses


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
    ordinary = jax.jit(jax.value_and_grad(relative_l2_loss))
    family = jnp.array([1, 2, 3, 4])
    for dtype in (jnp.float32, jnp.float64):
        losses = trainer_loss(512, dtype=dtype)
        evaluate = jax.jit(jax.value_and_grad(losses, argnums=(0, 2), has_aux=True))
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
    selected = trainer_loss(nx, data_k_max=3.0, domain_length=4 * np.pi)
    full = trainer_loss(nx)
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
        evaluate = jax.jit(jax.value_and_grad(trainer_loss(64, data_k_max=8.0, dtype=dtype), has_aux=True))
        target = jnp.ones((4, 64, 1), dtype=dtype)
        high = jnp.tile(jnp.array([1, 0, -1, 0], dtype=dtype), 16)[None, :, None]
        for prediction, truth in ((target + 0.125 * high, target), (target, target), (0 * target, 0 * target)):
            (loss, (full_l2, _)), gradient = evaluate(prediction, truth, truth, family)
            assert loss == 0 and bool(jnp.all(jnp.isfinite(gradient)))
            np.testing.assert_array_equal(gradient, 0.0)
            assert full_l2 > 0 if bool(jnp.any(prediction != truth)) else full_l2 == 0


def test_weighted_loss_keeps_family_metrics_unweighted() -> None:
    losses = jax.jit(trainer_loss(16))
    family = jnp.array([1, 1, 1, 2, 2, 2, 3, 3, 4, 1, 2, 4])
    errors = jnp.array([0.0, 0.125, 0.25, 0.5, 0.125, 0.0, 0.25, 0.5, 0.125, 0.5, 0.25, 0.0])
    target = jnp.broadcast_to(jnp.arange(16, dtype=jnp.float64)[None, :, None], (12, 16, 1))
    baseline = 0.75 * target
    prediction = (1 + errors[:, None, None]) * target
    weights = jnp.where(family == PhysicalFamilyId.JONSWAP_TMA, 3.0, 1.0)
    data_loss, (full_loss, flat) = losses(prediction, target, baseline, family, weights)
    np.testing.assert_allclose(data_loss, jnp.mean(weights * errors), rtol=1e-12)
    np.testing.assert_allclose(full_loss, jnp.mean(errors), rtol=1e-12)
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
    np.testing.assert_allclose(metrics[:, 4].sum(), full_loss)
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


def test_momentum_loss_is_universal() -> None:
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


def test_duplicate_filter_depths_preserve_predictions_and_parameter_gradients() -> None:
    nx = 32
    model = CraigSulemDNO(width=8, n_blocks=2, nested_blocks=1, latent=2, mult_hidden=4,
                          mult_layers=2, h_clip_max=0.5, surface_feature_scales=(1.,) * 7)
    inputs = 0.03 * jax.random.normal(jax.random.key(45), (16, nx, 2), dtype=jnp.float32)
    depth = jnp.log(jnp.asarray([0.2, 3.0, 0.4, 0.6] * 4, dtype=jnp.float32))[:, None]
    packed = jnp.asarray(trainer.pack_filter_rows(np.asarray(depth), 1, model.h_clip_max))
    assert packed.shape == (1, 12 + 16)
    params = cast(dict[str, Any], model.init(jax.random.key(0), inputs, depth)["params"])
    params["cs_block_0"]["phi_proj"]["kernel"] += 0.1
    params["cs_block_1"]["gamma"] += 0.1
    predict = trainer.build_apply_model(model)
    ref = predict({"params": params}, inputs, depth)[..., 0]
    args = trainer.build_parser().parse_args(["--dataset", "unused", "--norm", "scale"])
    component, _ = trainer.build_loss_functions(
        args, predict, nx, model.domain_length, {"feature_absmax": [1., 1.], "target_absmax": 1.},
        jnp.float32, 1, cs_model=model,
    )

    def loss(p: dict[str, Any], targets: jax.Array, rows: jax.Array | None) -> jax.Array:
        return component(p, inputs[..., 0], inputs[..., 1], targets, depth, jnp.ones(16), filter_rows=rows)[0]

    assert loss(params, ref, packed) < 1e-6
    evaluate = jax.jit(jax.value_and_grad(loss))
    full, packed_result = [evaluate(params, ref + 0.1 * inputs[..., 1], rows) for rows in (None, packed)]
    for a, b in zip(jax.tree.leaves(full), jax.tree.leaves(packed_result), strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-4, atol=2e-7)


def test_sparse_multiplier_grad_preserves_values_and_interpolates_parameter_derivatives() -> None:
    nx = 408  # The last interpolation interval runs from mode 200 to 204.
    model = CraigSulemDNO(width=8, n_blocks=2, nested_blocks=1, latent=2, mult_hidden=4,
                          mult_layers=2, mult_scaled_inputs=True, surface_feature_scales=(1.,) * 7)
    depth = jnp.log(jnp.array([[0.3], [6.]], dtype=jnp.float32))
    params = model.init(jax.random.key(4), jnp.zeros((2, nx, 2), jnp.float32), depth)["params"]
    full = trainer.depth_filters(model, params, depth, nx)
    sparse = trainer.depth_filters(model, params, depth, nx, sparse_grad=True)
    for a, b in zip(jax.tree.leaves(full), jax.tree.leaves(sparse), strict=True):
        np.testing.assert_allclose(a, b, rtol=2e-6, atol=2e-7)

    def probe(p: dict[str, Any], sparse_grad: bool) -> jax.Array:
        fields = jax.tree.leaves(trainer.depth_filters(model, p, depth, nx, sparse_grad=sparse_grad))
        responses = jnp.concatenate(fields, axis=-1)
        high = responses[:, 201] if sparse_grad else 0.75 * responses[:, 200] + 0.25 * responses[:, 204]
        return jnp.sum(responses[:, 192] + high)

    expected, actual = (jax.grad(probe)(params, sparse_grad) for sparse_grad in (False, True))
    for a, b in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_allclose(a, b, rtol=3e-5, atol=2e-6)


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
        packed_apply = trainer.build_apply_model(model)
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


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"[PASS] {name}", flush=True)
