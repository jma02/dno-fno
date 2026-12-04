"""CPU invariants for translation-tangent and momentum-production losses."""

from __future__ import annotations

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from translation_tangent_regularizer import (  # noqa: E402
    compute_phase_drift_loss,
    compute_phase_mechanism_loss,
    compute_translation_tangent_loss,
)
from solver.solvers.time_integrator import (  # noqa: E402
    dealiased_zakharov_xi_rhs,
    spectral_dx,
)


jax.config.update("jax_enable_x64", True)


def _inputs() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    n = 256
    x = jnp.arange(n, dtype=jnp.float64) * (2.0 * jnp.pi / n)
    k = jnp.fft.fftfreq(n, d=1.0 / n)
    eta = jnp.sin(x)[None, :]
    eta_x = jnp.cos(x)[None, :]
    target = -0.4 * eta_x
    depth = jnp.asarray([0.16], dtype=jnp.float64)
    return eta, target, depth, k


def _batched_inputs() -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    n = 256
    x = jnp.arange(n, dtype=jnp.float64) * (2.0 * jnp.pi / n)
    k = jnp.fft.fftfreq(n, d=1.0 / n)
    modes = jnp.asarray([1.0, 2.0, 3.0], dtype=x.dtype)
    eta = jnp.sin(modes[:, None] * x[None, :])
    eta_x = modes[:, None] * jnp.cos(modes[:, None] * x[None, :])
    target = -0.4 * eta_x
    prediction = target + 0.01 * jnp.sin((modes[:, None] + 1.0) * x[None, :])
    depth = jnp.asarray([0.16, 0.21, 0.09], dtype=eta.dtype)
    return eta, prediction, target, depth, k


def test_exact_prediction_has_zero_loss() -> None:
    eta, target, depth, k = _inputs()
    loss, selected_count = compute_translation_tangent_loss(
        eta, target, target, depth, k
    )
    np.testing.assert_allclose(loss, 0.0, atol=1e-14)
    np.testing.assert_allclose(selected_count, 1.0)
    assert loss.shape == selected_count.shape == ()


def test_local_objective_detects_globally_cancelling_error() -> None:
    eta, target, depth, k = _inputs()
    x = jnp.arange(eta.shape[-1], dtype=eta.dtype) * (2.0 * jnp.pi / eta.shape[-1])
    eta_x = jnp.cos(x)[None, :]
    cancelling_error = 0.02 * jnp.sin(x)[None, :] * eta_x
    prediction = target + cancelling_error
    global_projection = jnp.sum(cancelling_error * eta_x)
    np.testing.assert_allclose(global_projection, 0.0, atol=1e-14)
    loss, _ = compute_translation_tangent_loss(eta, prediction, target, depth, k)
    assert float(loss) > 1e-5


def test_rigid_speed_error_matches_analytic_loss() -> None:
    n = 256
    mode = 3
    speed_error = 0.02
    x = jnp.arange(n, dtype=jnp.float64) * (2.0 * jnp.pi / n)
    k = jnp.fft.fftfreq(n, d=1.0 / n)
    eta = jnp.sin(mode * x)[None, :]
    eta_x = mode * jnp.cos(mode * x)[None, :]
    target = -0.4 * eta_x
    prediction = target - speed_error * eta_x
    depth = jnp.asarray([0.16], dtype=eta.dtype)
    gravity = 2.0

    loss, _ = compute_translation_tangent_loss(
        eta, prediction, target, depth, k, denominator_eps=1e-12, gravity=gravity
    )
    np.testing.assert_allclose(
        loss,
        speed_error**2 / (gravity * float(depth[0])),
        rtol=5e-10,
        atol=1e-14,
    )


def test_rigid_speed_loss_is_independent_of_wave_number() -> None:
    n = 256
    x = jnp.arange(n, dtype=jnp.float64) * (2.0 * jnp.pi / n)
    k = jnp.fft.fftfreq(n, d=1.0 / n)
    modes = jnp.asarray([1.0, 4.0], dtype=x.dtype)
    eta = jnp.sin(modes[:, None] * x[None, :])
    eta_x = modes[:, None] * jnp.cos(modes[:, None] * x[None, :])
    target = -0.4 * eta_x
    prediction = target - 0.01 * eta_x
    depth = jnp.asarray([0.2, 0.2], dtype=eta.dtype)
    losses = [
        compute_translation_tangent_loss(
            eta[index : index + 1],
            prediction[index : index + 1],
            target[index : index + 1],
            depth[index : index + 1],
            k,
            denominator_eps=1e-12,
        )[0]
        for index in range(2)
    ]
    np.testing.assert_allclose(losses[0], losses[1], rtol=1e-9, atol=1e-14)


def test_loss_is_translation_invariant() -> None:
    eta, target, depth, k = _inputs()
    prediction = target + 0.01 * jnp.sin(2.0 * jnp.pi * jnp.arange(256) / 256)[None, :]
    loss, _ = compute_translation_tangent_loss(eta, prediction, target, depth, k)
    shifted_loss, _ = compute_translation_tangent_loss(
        jnp.roll(eta, 37, axis=-1),
        jnp.roll(prediction, 37, axis=-1),
        jnp.roll(target, 37, axis=-1),
        depth,
        k,
    )
    np.testing.assert_allclose(shifted_loss, loss, rtol=1e-12, atol=1e-14)


def test_per_sample_constant_offsets_leave_all_outputs_unchanged() -> None:
    eta, prediction, target, depth, k = _batched_inputs()
    baseline = compute_translation_tangent_loss(eta, prediction, target, depth, k)
    prediction_offsets = jnp.asarray([3.5, -0.7, 11.0])[:, None]
    target_offsets = jnp.asarray([-2.0, 4.25, 0.3])[:, None]
    shifted = compute_translation_tangent_loss(
        eta,
        prediction + prediction_offsets,
        target + target_offsets,
        depth,
        k,
    )
    np.testing.assert_allclose(shifted, baseline, rtol=1e-12, atol=1e-14)


def test_raw_and_precentered_inputs_have_identical_outputs() -> None:
    eta, prediction, target, depth, k = _batched_inputs()
    prediction = prediction + jnp.asarray([1.25, -8.0, 0.4])[:, None]
    target = target + jnp.asarray([-3.0, 2.5, 6.75])[:, None]
    raw = compute_translation_tangent_loss(eta, prediction, target, depth, k)
    precentered = compute_translation_tangent_loss(
        eta,
        prediction - jnp.mean(prediction, axis=-1, keepdims=True),
        target - jnp.mean(target, axis=-1, keepdims=True),
        depth,
        k,
    )
    np.testing.assert_allclose(raw, precentered, rtol=1e-12, atol=1e-14)


def test_flat_sample_is_gated_out() -> None:
    eta, target, depth, k = _inputs()
    eta = jnp.zeros_like(eta)
    loss, selected_count = compute_translation_tangent_loss(
        eta,
        target + 0.01 * jnp.sin(2.0 * jnp.pi * jnp.arange(256) / 256)[None, :],
        target,
        depth,
        k,
    )
    np.testing.assert_allclose(loss, 0.0, atol=1e-14)
    np.testing.assert_allclose(selected_count, 0.0, atol=1e-14)


def test_flat_samples_do_not_change_selected_mean() -> None:
    eta, target, depth, k = _inputs()
    prediction = (
        target
        - 0.02
        * jnp.cos(2.0 * jnp.pi * jnp.arange(eta.shape[-1]) / eta.shape[-1])[None, :]
    )

    loss, selected_count = compute_translation_tangent_loss(
        eta,
        prediction,
        target,
        depth,
        k,
    )
    assert float(loss) > 0.0
    np.testing.assert_allclose(selected_count, 1.0, atol=1e-14)
    mixed_loss, mixed_count = compute_translation_tangent_loss(
        jnp.concatenate((eta, jnp.zeros_like(eta))),
        jnp.concatenate((prediction, prediction)),
        jnp.concatenate((target, target)),
        jnp.concatenate((depth, depth)),
        k,
    )
    np.testing.assert_allclose(mixed_count, selected_count)
    np.testing.assert_allclose(mixed_loss, loss, rtol=1e-12, atol=1e-14)


def test_gradient_is_finite_and_nonzero() -> None:
    eta, target, depth, k = _inputs()
    prediction = target + 0.01 * jnp.sin(2.0 * jnp.pi * jnp.arange(256) / 256)[None, :]

    gradient, _ = jax.jit(
        jax.grad(compute_translation_tangent_loss, argnums=1, has_aux=True)
    )(eta, prediction, target, depth, k)
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert float(jnp.linalg.norm(gradient)) > 0.0


def test_sample_mask_matches_selected_loss_and_gradient() -> None:
    eta, prediction, target, depth, k = _batched_inputs()
    selected = jnp.asarray([0, 2])
    mask = jnp.asarray([True, False, True])
    loss_and_gradient = jax.jit(
        jax.value_and_grad(compute_translation_tangent_loss, argnums=1, has_aux=True)
    )
    for dtype in (jnp.float32, jnp.float64):
        inputs = tuple(
            value.astype(dtype) for value in (eta, prediction, target, depth)
        )
        (loss, count), gradient = loss_and_gradient(
            *inputs, k.astype(dtype), sample_mask=mask
        )
        (expected_loss, expected_count), expected_gradient = loss_and_gradient(
            *(value[selected] for value in inputs), k.astype(dtype)
        )
        tolerance = 1e-6 if dtype == jnp.float32 else 1e-12
        np.testing.assert_allclose(loss, expected_loss, rtol=tolerance, atol=1e-14)
        np.testing.assert_array_equal(count, expected_count)
        np.testing.assert_allclose(
            gradient[selected], expected_gradient, rtol=tolerance, atol=1e-14
        )
        np.testing.assert_array_equal(gradient[1], 0.0)


def test_mask_with_no_nonflat_samples_has_zero_loss_and_gradient() -> None:
    eta, prediction, target, depth, k = _batched_inputs()
    eta = eta.at[2].set(0.0)
    loss_and_gradient = jax.jit(
        jax.value_and_grad(compute_translation_tangent_loss, argnums=1, has_aux=True)
    )
    for mask in (jnp.zeros(3, dtype=jnp.bool_), jnp.asarray([False, False, True])):
        (loss, count), gradient = loss_and_gradient(
            eta, prediction, target, depth, k, sample_mask=mask
        )
        np.testing.assert_array_equal((loss, count), (0.0, 0.0))
        np.testing.assert_array_equal(gradient, 0.0)


def test_all_selected_mask_matches_default_exactly() -> None:
    eta, prediction, target, depth, k = _batched_inputs()
    eta = eta.at[2].set(0.0)
    loss_and_gradient = jax.jit(
        jax.value_and_grad(compute_translation_tangent_loss, argnums=1, has_aux=True)
    )
    for dtype in (jnp.float32, jnp.float64):
        inputs = tuple(
            value.astype(dtype) for value in (eta, prediction, target, depth, k)
        )
        (loss, count), gradient = loss_and_gradient(*inputs)
        (masked_loss, masked_count), masked_gradient = loss_and_gradient(
            *inputs, sample_mask=jnp.ones(3, dtype=jnp.bool_)
        )
        np.testing.assert_array_equal((masked_loss, masked_count), (loss, count))
        np.testing.assert_array_equal(masked_gradient, gradient)


def test_momentum_defect_matches_dealiased_rhs_including_high_mode_products() -> None:
    n = 128
    x = jnp.arange(n, dtype=jnp.float64) * (2 * jnp.pi / n)
    k = jnp.fft.fftfreq(n, d=1. / n)
    eta = (.03 * jnp.sin(3 * x) + .01 * jnp.cos(5 * x))[None]
    xi = (.04 * jnp.sin(3 * x) - .02 * jnp.cos(4 * x))[None]
    target = (.05 * jnp.sin(3 * x) + .08 * jnp.sin(17 * x))[None]
    error = (.01 * jnp.cos(3 * x) + .02 * jnp.sin(20 * x))[None]
    eta_x, xi_x = (spectral_dx(field, k) for field in (eta, xi))
    xi_defect = (dealiased_zakharov_xi_rhs(eta_x, xi_x, target + error)
                 - dealiased_zakharov_xi_rhs(eta_x, xi_x, target))
    residual = 200 * jnp.mean(xi_x * error - eta_x * xi_defect) / jnp.sqrt(jnp.mean(eta**2) * jnp.mean(xi_x**2))
    expected = residual**2 / (jnp.sqrt(residual**2 + 1e-14) + 1e-7)
    loss, count = compute_phase_mechanism_loss(
        eta, xi, target + error, target, k, horizon=200,
    )
    np.testing.assert_allclose(loss, expected, rtol=1e-12)
    np.testing.assert_array_equal(count, 1.)


def test_momentum_loss_gauge_translation_and_gradients() -> None:
    n = 128
    for dtype in (jnp.float32, jnp.float64):
        x = jnp.arange(n, dtype=dtype) * (2 * jnp.pi / n)
        k = jnp.fft.fftfreq(n, d=1. / n).astype(dtype)
        eta = (.03 * jnp.cos(5 * x) + .004 * jnp.cos(4 * x) + .003 * jnp.cos(6 * x))[None]
        xi = .02 * jnp.sin(5 * x)[None] + .1 * eta
        target = .05 * jnp.sin(5 * x)[None]
        prediction = target + .01 * jnp.cos(4 * x)[None] + .002 * jnp.cos(5 * x)[None]
        evaluate = jax.jit(jax.value_and_grad(compute_phase_mechanism_loss, argnums=2, has_aux=True))
        (loss, count), gradient = evaluate(eta, xi, prediction, target, k)
        assert float(loss) > 0 and bool(jnp.isfinite(gradient).all()) and float(jnp.linalg.norm(gradient)) > 0
        np.testing.assert_array_equal(count, 1.)
        offsets = (0., .7, -.3, .5)
        shifted = tuple(jnp.roll(field + offset, 13, axis=-1)
                        for field, offset in zip((eta, xi, prediction, target), offsets))
        (shifted_loss, shifted_count), shifted_gradient = evaluate(*shifted, k)
        tolerance = 5e-4 if dtype == jnp.float32 else 1e-10
        np.testing.assert_allclose((shifted_loss, shifted_count), (loss, count), rtol=tolerance, atol=1e-10)
        np.testing.assert_allclose(shifted_gradient, jnp.roll(gradient, 13, axis=-1), rtol=tolerance, atol=1e-5 if dtype == jnp.float32 else 1e-11)
        for inputs in ((eta, xi, target, target),
                       (jnp.zeros_like(eta), jnp.zeros_like(xi), prediction, target)):
            (zero, selected), zero_gradient = evaluate(*inputs, k)
            np.testing.assert_array_equal(zero, 0.)
            np.testing.assert_array_equal(zero_gradient, 0.)
            np.testing.assert_array_equal(selected, 1. if inputs[0] is eta else 0.)
        if dtype == jnp.float64:
            direction = prediction - target
            def objective(scale: float | jax.Array) -> jax.Array:
                return compute_phase_mechanism_loss(eta, xi, target + scale * direction, target, k)[0]
            analytical = jax.grad(objective)(1.)
            finite = (objective(1. + 1e-5) - objective(1. - 1e-5)) / 2e-5
            np.testing.assert_allclose(analytical, finite, rtol=1e-6, atol=1e-10)


def test_momentum_batched_selection_equals_individual_rows() -> None:
    n = 128
    x = jnp.arange(n, dtype=jnp.float64) * (2 * jnp.pi / n)
    k = jnp.fft.fftfreq(n, d=1. / n)
    carrier, offset = jnp.asarray([5, 7, 9]), jnp.asarray([1, 2, 3])
    modes = jnp.stack((carrier - offset, carrier, carrier + offset), axis=-1)
    eta = jnp.sum(jnp.asarray([.004, .03, .003])[None, :, None] * jnp.cos(modes[..., None] * x), axis=1)
    eta = eta.at[1].set(0.)
    xi = jnp.sum(.02 * jnp.sin(modes[..., None] * x), axis=1) * jnp.asarray([1., -1., -1.])[:, None]
    target = .05 * jnp.sin(carrier[:, None] * x)
    prediction = target + .01 * jnp.cos((carrier - offset)[:, None] * x) + .002 * jnp.cos(carrier[:, None] * x)
    evaluate = jax.jit(jax.value_and_grad(compute_phase_mechanism_loss, argnums=2, has_aux=True))
    (loss, count), gradient = evaluate(eta, xi, prediction, target, k)
    singles = []
    for row in (0, 2):
        (single, _), single_gradient = evaluate(
            *(field[row:row + 1] for field in (eta, xi, prediction, target)), k,
        )
        singles.append(single)
        np.testing.assert_allclose(gradient[row], single_gradient[0] / 2, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(loss, np.mean(singles), rtol=1e-11)
    np.testing.assert_array_equal(count, 2.)
    np.testing.assert_array_equal(gradient[1], 0.)


def _linear_wave_spectra(seed: int, n: int = 256) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Random linear wave field; right-going on even modes and left-going on odd modes up to 40, unless one-way."""
    rng = np.random.default_rng(seed)
    depth = float(rng.uniform(0.05, 5.0))
    k = np.arange(n // 2 + 1, dtype=np.float64)
    omega = np.sqrt(k * np.tanh(k * depth))
    modes = np.arange(1, 41)
    eta_hat = np.zeros(n // 2 + 1, complex)
    eta_hat[modes] = rng.normal(size=modes.size) + 1j * rng.normal(size=modes.size)
    sign = np.where(modes % 2 == 0, 1.0, -1.0) if seed % 2 else np.full(modes.size, 1.0 - 2.0 * (seed % 4 == 0))
    xi_hat = np.zeros_like(eta_hat)
    xi_hat[modes] = -sign * 1j * eta_hat[modes] / omega[modes]  # right-going xi = -i (g/omega) eta
    return eta_hat, xi_hat, omega, depth


def _phase_drift(eta_hat: np.ndarray, xi_hat: np.ndarray, error_hat: np.ndarray, depth: float) -> float:
    n = 2 * (eta_hat.size - 1)
    eta, xi, error = (jnp.asarray(np.fft.irfft(f, n=n))[None, :] for f in (eta_hat, xi_hat, error_hat))
    loss, count = compute_phase_drift_loss(eta, xi, error, jnp.zeros_like(error), jnp.asarray([depth]),
                                           jnp.fft.fftfreq(n, d=1.0 / n), horizon=200.0)
    assert count == 1.0
    return float(loss)


def test_phase_drift_matches_rigid_speed_and_dispersion_errors() -> None:
    for seed in range(8):
        eta_hat, xi_hat, omega, depth = _linear_wave_spectra(seed)
        k = np.arange(eta_hat.size, dtype=np.float64)
        norm = np.sqrt(np.sum(np.abs(eta_hat) ** 2))
        # One-way wave (either direction), error 0.003 eta_x: the phase speed changes by 0.0015. The fit's ridge
        # shrinks the curve by ~1e-4.
        if seed % 2 == 0:
            expected = 200.0 * 0.0015 * np.sqrt(np.sum(k**2 * np.abs(eta_hat) ** 2)) / norm
            np.testing.assert_allclose(_phase_drift(eta_hat, xi_hat, 0.003j * k * eta_hat, depth), expected, rtol=1e-3)
        # Two-way field, relative operator error 0.004 in G: every part's frequency changes by 0.002 omega, which a
        # single eta_x projection cannot see when the two directions carry similar energy.
        expected = 200.0 * 0.002 * np.sqrt(np.sum(omega**2 * np.abs(eta_hat) ** 2)) / norm
        error_hat = 0.004 * k * np.tanh(k * depth) * xi_hat
        np.testing.assert_allclose(_phase_drift(eta_hat, xi_hat, error_hat, depth), expected, rtol=1e-3)


def test_phase_drift_ignores_amplitude_error() -> None:
    eta_hat, xi_hat, _, depth = _linear_wave_spectra(0)
    assert _phase_drift(eta_hat, xi_hat, 0.01 * eta_hat, depth) < 1e-10


def test_phase_drift_masked_and_flat_rows_have_zero_gradient() -> None:
    n = 256
    rows = [_linear_wave_spectra(seed, n) for seed in (1, 2, 3)]
    eta, xi = (jnp.asarray(np.stack([np.fft.irfft(row[i], n=n) for row in rows])) for i in (0, 1))
    eta, xi = eta.at[1].set(0.0), xi.at[1].set(0.0)
    target = jnp.zeros_like(eta)
    prediction = jnp.asarray(np.random.default_rng(0).normal(size=eta.shape)) * 1e-3
    depth = jnp.asarray([row[3] for row in rows])
    k = jnp.fft.fftfreq(n, d=1.0 / n)
    evaluate = jax.jit(jax.value_and_grad(compute_phase_drift_loss, argnums=2, has_aux=True))
    for dtype in (jnp.float32, jnp.float64):
        inputs = (eta.astype(dtype), xi.astype(dtype), prediction.astype(dtype), target.astype(dtype),
                  depth.astype(dtype), k.astype(dtype))
        (loss, count), gradient = evaluate(*inputs, sample_mask=jnp.asarray([True, True, False]))
        (single, _), single_gradient = evaluate(*(value[:1] if value.ndim else value for value in inputs[:5]), k)
        np.testing.assert_array_equal(count, 1.0)
        np.testing.assert_allclose(loss, single, rtol=1e-5 if dtype == jnp.float32 else 1e-12)
        np.testing.assert_allclose(gradient[0], single_gradient[0], rtol=1e-4 if dtype == jnp.float32 else 1e-10,
                                   atol=1e-6 * float(jnp.max(jnp.abs(single_gradient))))
        np.testing.assert_array_equal(gradient[1:], 0.0)


if __name__ == "__main__":
    tests = (
        test_phase_drift_matches_rigid_speed_and_dispersion_errors,
        test_phase_drift_ignores_amplitude_error,
        test_phase_drift_masked_and_flat_rows_have_zero_gradient,
        test_exact_prediction_has_zero_loss,
        test_local_objective_detects_globally_cancelling_error,
        test_rigid_speed_error_matches_analytic_loss,
        test_rigid_speed_loss_is_independent_of_wave_number,
        test_loss_is_translation_invariant,
        test_per_sample_constant_offsets_leave_all_outputs_unchanged,
        test_raw_and_precentered_inputs_have_identical_outputs,
        test_flat_sample_is_gated_out,
        test_flat_samples_do_not_change_selected_mean,
        test_gradient_is_finite_and_nonzero,
        test_sample_mask_matches_selected_loss_and_gradient,
        test_mask_with_no_nonflat_samples_has_zero_loss_and_gradient,
        test_all_selected_mask_matches_default_exactly,
        test_momentum_defect_matches_dealiased_rhs_including_high_mode_products,
        test_momentum_loss_gauge_translation_and_gradients,
        test_momentum_batched_selection_equals_individual_rows,
    )
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
