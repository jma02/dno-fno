"""Active-mode phase-space-normalized complex loss for DNO data."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def compute_mode_balanced_loss(
    eta: jax.Array,
    gxi_prediction: jax.Array,
    gxi_target: jax.Array,
    depth: jax.Array,
    k_rfft: jax.Array,
    *,
    k_max: float = 128.0,
    gravity: float = 1.0,
    activity_threshold: float = 1e-4,
    denominator_eps: float = 1e-6,
    absolute_floor: float = 1e-24,
    huber_delta: float = 1.0,
    ratio_cap: float = 100.0,
    sample_weight: jax.Array | None = None,
) -> jax.Array:
    """Compare complex DNO coefficients with soft balance over active modes.

    For each positive Fourier mode, the physical reference scale is

    ``|q_*|^2 + omega(k, h)^2 |eta|^2``,

    where ``q = G(eta) xi`` and
    ``omega^2 = g |k| tanh(|k| h)``.  A soft activity mask prevents empty or
    numerical-noise modes from receiving the same weight as physical modes,
    while normalization by the scale keeps a small sideband from being hidden
    by a large carrier.  The mask and all target-derived scales are detached;
    gradients act only through the complex prediction error.

    The zero mode and modes above ``k_max`` are excluded.  Fourier
    transforms use forward normalization, making the floors independent of
    grid resolution.  ``sample_weight`` multiplies each sample's loss before
    the batch mean.
    """
    real_dtype = eta.dtype
    eta_hat, prediction_hat, target_hat = (
        jnp.fft.rfft(field, axis=-1, norm="forward")
        for field in (eta, gxi_prediction, gxi_target)
    )

    k_abs = jnp.abs(k_rfft).astype(real_dtype)
    omega_squared = (
        jnp.asarray(gravity, dtype=real_dtype)
        * k_abs[None, :]
        * jnp.tanh(depth[:, None] * k_abs[None, :])
    )
    physical_scale = (
        jnp.abs(target_hat) ** 2 + omega_squared * jnp.abs(eta_hat) ** 2
    ).astype(real_dtype)
    physical_scale = jax.lax.stop_gradient(physical_scale)

    band = (k_abs > 0.0) & (k_abs <= jnp.asarray(k_max, dtype=real_dtype))
    band_scale = jnp.where(band[None, :], physical_scale, 0.0)
    sample_scale = jnp.max(band_scale, axis=-1, keepdims=True)
    floor = jnp.asarray(absolute_floor, dtype=real_dtype)
    denominator_floor, activity_floor = (
        jnp.asarray(coefficient, dtype=real_dtype) * sample_scale + floor
        for coefficient in (denominator_eps, activity_threshold)
    )
    soft_activity = physical_scale / (physical_scale + activity_floor)
    mode_weight = jax.lax.stop_gradient(jnp.where(band[None, :], soft_activity, 0.0))

    squared_error = jnp.abs(prediction_hat - target_hat) ** 2
    squared_ratio = squared_error / (physical_scale + denominator_floor)
    clipped_ratio = jnp.minimum(squared_ratio, jnp.asarray(ratio_cap, dtype=real_dtype))
    scaled_ratio = clipped_ratio / jnp.asarray(huber_delta, dtype=real_dtype) ** 2
    penalty = 2.0 * clipped_ratio / (jnp.sqrt(1.0 + scaled_ratio) + 1.0)

    active_weight = jnp.sum(mode_weight, axis=-1)
    per_sample_loss = jnp.sum(mode_weight * penalty, axis=-1) / jnp.maximum(
        active_weight, floor
    )
    return jnp.mean(per_sample_loss if sample_weight is None else sample_weight * per_sample_loss)
