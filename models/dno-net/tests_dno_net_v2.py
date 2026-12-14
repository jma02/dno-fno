"""CPU invariants for the paper's analytic-baseline and tied-filter neural DNO.

    JAX_PLATFORMS=cpu uv run --no-sync models/dno-net/tests_dno_net_v2.py
"""

from __future__ import annotations

import os
from math import pi
from pathlib import Path
import sys
from typing import Any, cast
from unittest.mock import patch

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "True")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import jax
import jax.numpy as jnp
from flax.core import freeze, unfreeze
from flax.typing import FrozenVariableDict

from dno_net_v2 import CraigSulemBlock, CraigSulemDNO, DepthAwareMultiplier
from solver.solvers.dno_series_jax import dno_series_eval

jax.config.update("jax_enable_x64", True)
VariableState = FrozenVariableDict | dict[str, Any]


def _model(
    *, nested_blocks: int = 0,
    surface_feature_scales: tuple[float, ...] = (1.0,) * 7,
) -> CraigSulemDNO:
    return CraigSulemDNO(
        width=32, n_blocks=2, latent=8, mult_hidden=16,
        nested_blocks=nested_blocks, surface_feature_scales=surface_feature_scales,
        domain_length=2 * pi,
    )


def _state(nx: int = 64) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    x = jnp.linspace(0.0, 2.0 * jnp.pi, nx, endpoint=False, dtype=jnp.float64)
    eta = 0.04 * jnp.cos(3.0 * x)[None, :] + 0.015 * jnp.sin(5.0 * x)[None, :]
    xi = 0.07 * jnp.sin(2.0 * x)[None, :] - 0.02 * jnp.cos(7.0 * x)[None, :]
    depth = jnp.log(jnp.asarray([[0.8]], dtype=jnp.float64))
    return eta, xi, depth


def _activate_residual(variables: VariableState) -> FrozenVariableDict:
    """Replace zero-init block projections to mimic a trained checkpoint."""
    mutable = unfreeze(variables)
    for block_idx in range(2):
        block = mutable["params"][f"cs_block_{block_idx}"]
        key = jax.random.PRNGKey(100 + block_idx)
        if "gamma" in block:
            block["gamma"] = 0.2 * jax.random.normal(key, block["gamma"].shape, dtype=block["gamma"].dtype)
        else:
            kernel = block["phi_proj"]["kernel"]
            block["phi_proj"]["kernel"] = 0.2 * jax.random.normal(key, kernel.shape, dtype=kernel.dtype)
    return freeze(mutable)


def _learned_residual(
    model: CraigSulemDNO,
    variables: VariableState,
    eta: jnp.ndarray,
    xi: jnp.ndarray,
    depth: jnp.ndarray,
) -> jnp.ndarray:
    """Inspect the correction without subtracting two rounded FP32 predictions."""
    inputs = jnp.stack((eta, xi), axis=-1)
    with (
        patch.object(CraigSulemDNO, "_linear_baseline", lambda self, xi, depth: jnp.zeros_like(xi)),
        patch.object(CraigSulemDNO, "_g1_baseline", lambda self, eta, xi, depth: jnp.zeros_like(xi)),
    ):
        return cast(jax.Array, model.apply(variables, inputs, depth))[..., 0]


def test_fourier_inference_matches_native_correction() -> None:
    from scripts import benchmark_dno_fusion as fusion
    from solver.evals.model_rollout import LoadedRun

    eta, xi, _ = _state()
    eta = jnp.concatenate((eta, jnp.roll(eta, 7, axis=-1))).astype(jnp.float32)
    xi = jnp.concatenate((xi, .7*jnp.roll(xi, 3, axis=-1))).astype(jnp.float32)
    depth = jnp.log(jnp.asarray([[.8], [.04]], dtype=jnp.float32))
    model = _model(nested_blocks=1,
                   surface_feature_scales=(.3, .1, .04, .7, 2., .5, .3))
    variables = _activate_residual(model.init(jax.random.PRNGKey(84), jnp.stack((eta, xi), axis=-1), depth))
    loaded = LoadedRun(model, unfreeze(variables)["params"], {},
                       {"feature_absmax": [1., 1.], "target_absmax": 1.}, "scale", 0)
    with patch.object(fusion, "sandwich", lambda surface, potential, symbols, **_: (
        symbols * jnp.fft.rfft(surface[:, None, :] * jnp.fft.irfft(symbols * potential[:, None, :], n=64))
    )):
        for batch in (1, 2):
            predict = fusion.build_variant(loaded, depth[:batch], 64, "fourier_round", return_components=True)
            full_hat, correction_hat = predict(jnp.fft.rfft(eta[:batch]), jnp.fft.rfft(xi[:batch]))
            native = cast(jax.Array, model.apply(
                variables, jnp.stack((eta[:batch], xi[:batch]), axis=-1), depth[:batch],
            ))[..., 0]
            expected_hat = jnp.fft.rfft(native).at[..., 0].set(0)
            assert float(jnp.linalg.norm(full_hat-expected_hat)/jnp.linalg.norm(expected_hat)) < 3e-6
            native_hat = jnp.fft.rfft(_learned_residual(model, variables, eta[:batch], xi[:batch], depth[:batch]))
            native_hat = native_hat.at[..., 0].set(0)
            assert float(jnp.linalg.norm(correction_hat-native_hat)/jnp.linalg.norm(native_hat)) < 3e-6


def test_reflection_encoder_matches_full_prediction_average() -> None:
    """Average nonzero geometry heads, not two complete DNO evaluations."""
    from scripts import benchmark_dno_fusion as fusion
    from solver.evals.model_rollout import LoadedRun

    nx = 64
    eta, xi, _ = _state(nx)
    eta = jnp.concatenate((eta, jnp.roll(eta, 7, axis=-1)), axis=0)
    xi = jnp.concatenate((xi, 0.6 * jnp.roll(xi, 3, axis=-1)), axis=0)
    reflection = (-jnp.arange(nx)) % nx
    for batch in (1, 2):
        model = _model(
            nested_blocks=1,
            surface_feature_scales=(0.3, 0.1, 0.04, 0.7, 2.0, 0.5, 0.3),
        )
        depth = jnp.log(jnp.asarray([[0.8], [0.04]], dtype=jnp.float32)[:batch])
        variables = _activate_residual(model.init(
            jax.random.PRNGKey(701), jnp.stack((eta[:batch], xi[:batch]), axis=-1).astype(jnp.float32), depth,
        ))
        loaded = LoadedRun(
            model, unfreeze(variables)["params"], {},
            {"feature_absmax": [1.0, 1.0], "target_absmax": 1.0}, "scale", 0,
        )
        # Only the G1 CUDA sandwich is substituted; all geometry, nested branches,
        # cached filters, reflection averaging, and output assembly are production.
        with patch.object(fusion, "sandwich", lambda surface, potential, symbols, **_: (
            symbols * jnp.fft.rfft(
                surface[:, None, :] * jnp.fft.irfft(symbols * potential[:, None, :], n=nx),
            )
        )):
            ordinary = fusion.build_variant(loaded, depth, nx, "fourier_round", return_components=True)
            disabled = fusion.build_variant(
                loaded, depth, nx, "fourier_round", return_components=True, reflection_encoder=False,
            )
            averaged = fusion.build_variant(
                loaded, depth, nx, "fourier_round", return_components=True, reflection_encoder=True,
            )
            eta_hat, xi_hat = jnp.fft.rfft(eta[:batch]), jnp.fft.rfft(xi[:batch])
            raw = ordinary(eta_hat, xi_hat)
            for actual, expected in zip(disabled(eta_hat, xi_hat), raw):
                assert jnp.array_equal(actual, expected)
            reflected = ordinary(jnp.conj(eta_hat), jnp.conj(xi_hat))
            predicted = averaged(eta_hat, xi_hat)
            assert float(jnp.linalg.norm(raw[1])) > 1e-6
            for actual, first, second in zip(predicted, raw, reflected):
                expected = 0.5 * (first + jnp.conj(second))
                assert float(jnp.linalg.norm(actual - expected) / jnp.linalg.norm(expected)) < 3e-6
            for index, (actual, expected) in enumerate(zip(
                averaged(jnp.conj(eta_hat), jnp.conj(xi_hat)), predicted,
            )):
                relative = float(jnp.linalg.norm(actual - jnp.conj(expected)) / jnp.linalg.norm(expected))
                # Two independently rounded FP32 encoder evaluations contribute
                # to covariance; the direct-average check above keeps its 3e-6 budget.
                assert relative < 6e-6, (batch, index, relative)
            other_hat = jnp.fft.rfft(jnp.roll(xi[:batch], 11, axis=-1))
            other = averaged(eta_hat, other_hat)
            mixed = averaged(eta_hat, 0.3 * xi_hat - 0.7 * other_hat)
            for actual, first, second in zip(mixed, predicted, other):
                expected = 0.3 * first - 0.7 * second
                assert float(jnp.linalg.norm(actual - expected) / jnp.linalg.norm(expected)) < 3e-6
            # Confirm that the Fourier conjugation above is x_j -> x_{-j}, not reversal.
            assert jnp.allclose(jnp.fft.irfft(jnp.conj(eta_hat), n=nx), eta[:batch, reflection], atol=1e-14)


def test_order_two_has_zero_value_and_first_variation() -> None:
    """R(0,xi) and D_eta R(0,xi) are structural zeros after nonzero weights."""
    eta, xi, depth = _state()
    model = _model()
    inputs = jnp.stack((eta, xi), axis=-1)
    variables = _activate_residual(model.init(jax.random.PRNGKey(1), inputs, depth))

    def residual(surface: jnp.ndarray) -> jnp.ndarray:
        return _learned_residual(model, variables, surface, xi, depth)

    eta_zero = jnp.zeros_like(eta)
    value_zero, first_variation = jax.jvp(residual, (eta_zero,), (eta,))
    assert jnp.max(jnp.abs(value_zero)) < 1e-14
    assert jnp.max(jnp.abs(first_variation)) < 1e-14


def test_order_two_is_quadratic_near_zero() -> None:
    """The diagnostic ||R(eps*eta)||/eps tends to zero linearly in eps."""
    eta, xi, depth = _state()
    model = _model()
    inputs = jnp.stack((eta, xi), axis=-1)
    variables = _activate_residual(model.init(jax.random.PRNGKey(2), inputs, depth))
    epsilons = (0.25, 0.125, 0.0625)
    quotients = [
        jnp.linalg.norm(_learned_residual(model, variables, eps * eta, xi, depth)) / eps
        for eps in epsilons
    ]

    assert all(float(value) > 0.0 for value in quotients)
    assert float(quotients[1]) < 0.65 * float(quotients[0])
    assert float(quotients[2]) < 0.65 * float(quotients[1])


def test_learned_operator_is_self_adjoint_and_linear() -> None:
    eta, xi, depth = _state()
    psi = jnp.roll(xi, 9, axis=-1) + 0.03
    for nested_blocks in (0, 1, 2):
        model = _model(nested_blocks=nested_blocks)
        variables = _activate_residual(model.init(jax.random.PRNGKey(3), jnp.stack((eta, xi), axis=-1), depth))
        q_xi = cast(jax.Array, model.apply(variables, jnp.stack((eta, xi), axis=-1), depth))[..., 0]
        q_psi = cast(jax.Array, model.apply(variables, jnp.stack((eta, psi), axis=-1), depth))[..., 0]
        assert jnp.allclose(jnp.vdot(psi, q_xi), jnp.vdot(q_psi, xi), rtol=1e-11, atol=1e-14)
        mixed = cast(jax.Array, model.apply(
            variables, jnp.stack((eta, .3 * xi - .7 * psi), axis=-1), depth,
        ))[..., 0]
        assert jnp.allclose(mixed, .3 * q_xi - .7 * q_psi, rtol=1e-11, atol=1e-14)


def test_true_depth_analytic_baseline_and_zero_initial_correction() -> None:
    eta, xi, _ = _state()
    model = _model().clone(domain_length=8 * pi, eta_scale=.17, xi_scale=.08, target_scale=.13)
    for dtype in (jnp.float32, jnp.float64):
        inputs = jnp.broadcast_to(jnp.stack((eta, xi), axis=-1), (2, eta.shape[-1], 2)).astype(dtype)
        depth = jnp.log(jnp.asarray([[.8], [12.]], dtype=dtype))
        variables = model.init(jax.random.PRNGKey(12), inputs, depth)
        prediction, baseline = cast(tuple[jax.Array, jax.Array], model.apply(
            variables, inputs, depth, return_baseline=True,
        ))
        physical = (
            (inputs[..., 0] * model.eta_scale).astype(jnp.float64),
            (inputs[..., 1] * model.xi_scale).astype(jnp.float64),
            .25 * jnp.arange(eta.shape[-1] // 2 + 1, dtype=jnp.float64),
            jnp.exp(depth).astype(jnp.float64),
        )
        expected = dno_series_eval(*physical, order=1)[..., None] / model.target_scale
        assert jnp.array_equal(prediction, cast(jax.Array, model.apply(variables, inputs, depth)))
        assert jnp.array_equal(prediction, baseline)
        tolerance = 2e-6 if dtype == jnp.float32 else 1e-11
        assert float(jnp.linalg.norm(baseline - expected) / jnp.linalg.norm(expected)) < tolerance
        clipped_depth = jnp.minimum(depth, jnp.log(model.h_clip_max))
        clipped_prediction = cast(jax.Array, model.apply(variables, inputs, clipped_depth))
        assert jnp.array_equal(clipped_prediction[0], prediction[0])
        assert float(jnp.linalg.norm(clipped_prediction[1] - prediction[1])) > 1e-5
        if dtype == jnp.float64:
            active = _activate_residual(variables)
            correction = _learned_residual(model, active, inputs[..., 0], inputs[..., 1], depth)
            clipped_correction = _learned_residual(model, active, inputs[..., 0], inputs[..., 1], clipped_depth)
            assert float(jnp.linalg.norm(correction)) > 0
            assert jnp.allclose(correction, clipped_correction, rtol=1e-9, atol=1e-14)


def test_fp64_g0_keeps_g1_and_learned_correction_unchanged() -> None:
    nx = 256
    eta, xi, _ = _state(nx)
    inputs = jnp.broadcast_to(jnp.stack((eta, xi), axis=-1), (2, nx, 2)).astype(jnp.float32)
    eta, xi = inputs[..., 0], inputs[..., 1]
    depth = jnp.log(jnp.asarray([[.04], [12.]], dtype=jnp.float32))
    control = _model(nested_blocks=1).clone(domain_length=8 * pi, xi_scale=.08, target_scale=.13)
    wide = control.clone(g0_fp64=True)
    variables = _activate_residual(control.init(jax.random.key(17), inputs, depth))

    # Independent two-sided Fourier reference, including the Nyquist component of the rounded input.
    k = .25 * jnp.fft.fftfreq(nx, d=1 / nx, dtype=jnp.float64)
    symbol = k * jnp.tanh(jnp.exp(depth).astype(jnp.float64) * k)
    spectrum = jnp.fft.fft((xi * control.xi_scale).astype(jnp.float64))
    expected = (jnp.fft.ifft(symbol * spectrum).real / control.target_scale).astype(jnp.float32)
    linear = wide._linear_baseline(xi, depth)
    assert linear.dtype == xi.dtype
    assert jnp.allclose(linear, expected, rtol=0, atol=1e-12)
    assert not jnp.array_equal(linear, control._linear_baseline(xi, depth))
    g1 = control._g1_baseline(eta, xi, depth)
    assert jnp.array_equal(wide._g1_baseline(eta, xi, depth), g1)
    correction = _learned_residual(control, variables, eta, xi, depth)
    assert jnp.linalg.norm(correction) > 0
    assert jnp.array_equal(_learned_residual(wide, variables, eta, xi, depth), correction)
    prediction = cast(jax.Array, wide.apply(variables, inputs, depth))
    assert prediction.dtype == inputs.dtype
    assert jnp.array_equal(prediction[..., 0], linear + g1 + correction)


def test_surface_feature_scaling_folds_into_first_projection() -> None:
    eta, xi, depth = _state()
    inputs = jnp.stack((eta, xi), axis=-1)
    scales = (.2, .04, .008, 2., 8., .7, .3)
    normalized = _model(surface_feature_scales=scales)
    folded = normalized.clone(surface_feature_scales=(1.,) * 7)
    variables = _activate_residual(normalized.init(jax.random.PRNGKey(15), inputs, depth))
    variables = jax.tree.map(lambda value: value.astype(eta.dtype), variables)
    folded_variables = unfreeze(variables)
    folded_variables["params"]["eta_feat_proj"]["kernel"] /= jnp.asarray(scales)[:, None]
    expected = cast(jax.Array, normalized.apply(variables, inputs, depth))
    actual = cast(jax.Array, folded.apply(folded_variables, inputs, depth))
    assert jnp.allclose(actual, expected, rtol=1e-12, atol=1e-14)
    assert jnp.linalg.norm(_learned_residual(normalized, variables, eta, xi, depth)) > 0


def test_surface_context_is_nonlocal_and_depth_conditioned() -> None:
    eta, xi, _ = _state()
    eta = jnp.zeros_like(eta).at[:, 0].set(.04)
    inputs = jnp.broadcast_to(jnp.stack((eta, xi), axis=-1), (2, eta.shape[-1], 2))
    depth = jnp.log(jnp.asarray([[.1], [.8]], dtype=eta.dtype))
    model = _model()
    variables = unfreeze(_activate_residual(model.init(jax.random.PRNGKey(16), inputs, depth)))
    # Isolate the local eta input so the context filter supplies all nonlocal support.
    variables["params"]["eta_feat_proj"]["kernel"] = variables["params"]["eta_feat_proj"]["kernel"].at[1:].set(0)
    output, captured = model.apply(
        variables, inputs, depth,
        capture_intermediates=lambda module, _: module.name in ("eta_context_in", "eta_context_expand"),
    )
    local = cast(jax.Array, captured["intermediates"]["eta_context_in"]["__call__"][0])
    context = cast(jax.Array, captured["intermediates"]["eta_context_expand"]["__call__"][0])
    assert jnp.all(local[:, 1:, :] == 0)
    assert jnp.linalg.norm(context[:, 1:, :]) > 1e-8
    assert jnp.linalg.norm(context[0] - context[1]) > 1e-8
    translated = cast(jax.Array, model.apply(variables, jnp.roll(inputs, 7, axis=1), depth))
    assert jnp.allclose(translated, jnp.roll(output, 7, axis=1), rtol=1e-10, atol=1e-13)


def test_surface_context_has_live_gradients() -> None:
    eta, xi, depth = _state()
    inputs = jnp.stack((eta, xi), axis=-1)
    model = _model()
    variables = model.init(jax.random.PRNGKey(17), inputs, depth)
    variables = _activate_residual(variables)
    gradient = jax.grad(lambda params: jnp.mean(cast(jax.Array, model.apply(
        {"params": params}, inputs, depth,
    )) ** 2))(variables["params"])
    for name in ("eta_context_in", "eta_context_hidden", "eta_context_out", "eta_context_expand"):
        assert jnp.linalg.norm(gradient[name]["kernel"]) > 1e-15
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(gradient))


def test_nested_branch_formula_and_gradients() -> None:
    eta, xi, depth = _state()
    features = jnp.stack((eta, eta**2), axis=-1)
    block = CraigSulemBlock(4, 2 * pi, 5.0, 16, nested=True)
    variables = unfreeze(block.init(jax.random.PRNGKey(19), features, xi, depth, eta_norm=eta))
    assert set(variables["params"]) == {"m_shared", "m_inner", "gamma"}
    assert variables["params"]["gamma"].dtype == jnp.float32
    assert jnp.all(block.apply(variables, features, xi, depth, eta_norm=eta) == 0)
    variables["params"]["gamma"] = jnp.asarray([0.1, -0.2, 0.3, -0.4], dtype=jnp.float32)
    multiplier = DepthAwareMultiplier(4, 2 * pi, 5.0, 16)
    outer, inner = (cast(jax.Array, multiplier.apply(
        {"params": variables["params"][name]}, depth, eta.shape[-1] // 2 + 1,
    )) for name in ("m_shared", "m_inner"))
    field = jnp.fft.irfft(outer * jnp.fft.rfft(xi)[..., None], n=eta.shape[-1], axis=1)
    field = jnp.fft.irfft(inner * jnp.fft.rfft(eta[..., None] * field, axis=1), n=eta.shape[-1], axis=1)
    expected = jnp.fft.irfft(jnp.sum(
        outer * jnp.fft.rfft(variables["params"]["gamma"] * eta[..., None] * field, axis=1), axis=-1,
    ), n=eta.shape[-1])
    actual = cast(jax.Array, block.apply(variables, features, xi, depth, eta_norm=eta))
    assert jnp.allclose(actual, expected, rtol=1e-12, atol=1e-15)
    gradient = jax.grad(lambda params: jnp.mean(cast(jax.Array, block.apply(
        {"params": params}, features, xi, depth, eta_norm=eta,
    )) ** 2))(variables["params"])
    assert jnp.linalg.norm(gradient["gamma"]) > 0
    for name in ("m_shared", "m_inner"):
        for layer in ("hidden", "out"):
            assert jnp.linalg.norm(gradient[name][layer]["kernel"]) > 0
    assert all(jnp.all(jnp.isfinite(leaf)) for leaf in jax.tree.leaves(gradient))


def test_nested_model_replacement_preserves_structure() -> None:
    eta, xi, depth = _state()
    inputs = jnp.stack((eta, xi), axis=-1)
    scales = (0.2, 0.04, 0.008, 2., 8., 0.7, 0.3)
    original = _model(surface_feature_scales=scales)
    original_variables = original.init(jax.random.PRNGKey(20), inputs, depth)
    for nested_blocks in (1, 2):
        model = original.clone(nested_blocks=nested_blocks)
        variables = model.init(jax.random.PRNGKey(20), inputs, depth)
        for name, parameters in original_variables["params"].items():
            if name.startswith("cs_block_") and int(name.rsplit("_", 1)[-1]) >= model.n_blocks - nested_blocks:
                parameters = {"m_shared": parameters["m_shared"]}
                assert set(variables["params"][name]) == {"m_shared", "m_inner", "gamma"}
            for key, value in parameters.items():
                assert all(jnp.array_equal(a, b) for a, b in zip(
                    jax.tree.leaves(value), jax.tree.leaves(variables["params"][name][key]), strict=True,
                ))
        assert jnp.array_equal(
            cast(jax.Array, model.apply(variables, inputs, depth)),
            cast(jax.Array, original.apply(original_variables, inputs, depth)),
        )
        variables = _activate_residual(variables)
        psi = jnp.roll(xi, 9, axis=-1)
        actual = _learned_residual(model, variables, eta, xi, depth)
        if nested_blocks == model.n_blocks:
            unscaled = _learned_residual(model.clone(surface_feature_scales=(1.,) * 7), variables, eta, xi, depth)
            assert jnp.allclose(actual, unscaled / scales[0]**2, rtol=1e-10, atol=1e-14)
        other = _learned_residual(model, variables, eta, psi, depth)
        assert jnp.allclose(jnp.vdot(psi, actual), jnp.vdot(other, xi), rtol=1e-11, atol=1e-14)
        mixed = _learned_residual(model, variables, eta, 0.3 * xi - 0.7 * psi, depth)
        assert jnp.allclose(mixed, 0.3 * actual - 0.7 * other, rtol=1e-10, atol=1e-14)
        shifted = _learned_residual(model, variables, jnp.roll(eta, 7, axis=-1), jnp.roll(xi, 7, axis=-1), depth)
        assert jnp.allclose(shifted, jnp.roll(actual, 7, axis=-1), rtol=1e-10, atol=1e-14)


if __name__ == "__main__":
    for name, test in tuple(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"[PASS] {name}", flush=True)
