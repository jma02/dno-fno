"""CPU invariants for the universal mode-balanced complex DNO loss."""

from __future__ import annotations

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mode_balanced_regularizer import (  # noqa: E402
    compute_mode_balanced_loss,
)


jax.config.update("jax_enable_x64", True)


def _grid(n: int = 512) -> tuple[jax.Array, jax.Array]:
    x = jnp.arange(n, dtype=jnp.float64) * (2.0 * jnp.pi / n)
    k_rfft = jnp.fft.rfftfreq(n, d=1.0 / n)
    return x, k_rfft


def _omega(mode: int, depth: float, gravity: float = 1.0) -> float:
    return float(np.sqrt(gravity * mode * np.tanh(mode * depth)))


def _loss(
    eta: jax.Array,
    prediction: jax.Array,
    target: jax.Array,
    depth: jax.Array,
    *,
    k_max: float = 128.0,
) -> jax.Array:
    _, k_rfft = _grid(eta.shape[-1])
    return compute_mode_balanced_loss(
        eta,
        prediction,
        target,
        depth,
        k_rfft,
        k_max=k_max,
    )


def test_exact_prediction_has_zero_loss() -> None:
    x, _ = _grid()
    eta = jnp.sin(5.0 * x)[None, :]
    target = jnp.cos(5.0 * x)[None, :]
    loss = _loss(eta, target, target, jnp.asarray([0.3], dtype=eta.dtype))

    np.testing.assert_allclose(loss, 0.0, atol=1e-15)
    assert loss.shape == ()


def test_complex_loss_detects_amplitude_and_phase_error() -> None:
    x, _ = _grid()
    depth_value = 0.4
    mode = 7
    omega = _omega(mode, depth_value)
    eta = jnp.cos(mode * x)[None, :]
    target = omega * jnp.cos(mode * x)[None, :]
    amplitude_prediction = 1.2 * target
    phase_prediction = omega * jnp.cos(mode * x + 0.2)[None, :]
    depth = jnp.asarray([depth_value], dtype=eta.dtype)

    amplitude_loss = _loss(eta, amplitude_prediction, target, depth)
    phase_loss = _loss(eta, phase_prediction, target, depth)

    assert float(amplitude_loss) > 1e-3
    assert float(phase_loss) > 1e-3


def test_sideband_fractional_error_has_comparable_weight_to_carrier() -> None:
    x, _ = _grid()
    depth_value = 0.7
    carrier_mode = 17
    sideband_mode = 19
    sideband_amplitude = 0.05
    carrier = jnp.cos(carrier_mode * x)
    sideband = sideband_amplitude * jnp.cos(sideband_mode * x)
    eta = (carrier + sideband)[None, :]
    target = (
        _omega(carrier_mode, depth_value) * carrier
        + _omega(sideband_mode, depth_value) * sideband
    )[None, :]
    carrier_error = 0.1 * _omega(carrier_mode, depth_value) * carrier
    sideband_error = 0.1 * _omega(sideband_mode, depth_value) * sideband
    depth = jnp.asarray([depth_value], dtype=eta.dtype)

    carrier_loss = _loss(eta, target + carrier_error, target, depth)
    sideband_loss = _loss(eta, target + sideband_error, target, depth)
    loss_ratio = float(sideband_loss / carrier_loss)

    assert 0.9 < loss_ratio < 1.1


def test_zero_and_out_of_band_modes_are_finite_and_inactive() -> None:
    x, _ = _grid()
    zeros = jnp.zeros((1, x.size), dtype=x.dtype)
    prediction = (2.0 + jnp.cos(150.0 * x))[None, :]
    loss = _loss(
        zeros,
        prediction,
        zeros,
        jnp.asarray([0.2], dtype=x.dtype),
    )

    np.testing.assert_allclose(loss, 0.0, atol=1e-15)


def test_loss_is_translation_invariant() -> None:
    x, _ = _grid()
    eta = (jnp.cos(11.0 * x) + 0.1 * jnp.cos(13.0 * x))[None, :]
    target = (jnp.sin(11.0 * x) + 0.08 * jnp.sin(13.0 * x))[None, :]
    prediction = target + 0.03 * jnp.cos(13.0 * x)[None, :]
    depth = jnp.asarray([0.25], dtype=eta.dtype)
    shift = 73
    loss = _loss(eta, prediction, target, depth)
    shifted_loss = _loss(
        jnp.roll(eta, shift, axis=-1),
        jnp.roll(prediction, shift, axis=-1),
        jnp.roll(target, shift, axis=-1),
        depth,
    )

    np.testing.assert_allclose(shifted_loss, loss, rtol=1e-12, atol=1e-15)


def test_prediction_gradient_is_finite_and_nonzero() -> None:
    x, k_rfft = _grid()
    eta = jnp.cos(9.0 * x)[None, :]
    target = jnp.sin(9.0 * x)[None, :]
    prediction = target + 0.02 * jnp.cos(9.0 * x)[None, :]
    depth = jnp.asarray([0.5], dtype=eta.dtype)

    gradient = jax.grad(compute_mode_balanced_loss, argnums=1)(
        eta, prediction, target, depth, k_rfft
    )
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert float(jnp.linalg.norm(gradient)) > 0.0


if __name__ == "__main__":
    tests = (
        test_exact_prediction_has_zero_loss,
        test_complex_loss_detects_amplitude_and_phase_error,
        test_sideband_fractional_error_has_comparable_weight_to_carrier,
        test_zero_and_out_of_band_modes_are_finite_and_inactive,
        test_loss_is_translation_invariant,
        test_prediction_gradient_is_finite_and_nonzero,
    )
    for test in tests:
        test()
        print(f"[PASS] {test.__name__}")
