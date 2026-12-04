"""Translation-tangent and momentum-production losses for Dirichlet--Neumann data."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from solver.solvers.time_integrator import _spectral_truncate_real, _spectral_upsample_real


def _centered_error(prediction: jax.Array, target: jax.Array) -> tuple[jax.Array, jax.Array]:
    centered_target = target - jnp.mean(target, axis=-1, keepdims=True)
    error = prediction - jnp.mean(prediction, axis=-1, keepdims=True) - centered_target
    return error, centered_target


def compute_phase_mechanism_loss(
    eta: jax.Array,
    xi: jax.Array,
    gxi_prediction: jax.Array,
    gxi_target: jax.Array,
    k: jax.Array,
    *,
    horizon: float = 1.0,
    charbonnier_eps: float = 1e-7,
    sample_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Match the momentum production of the target RHS, with a smooth absolute loss.

    The residual is T*mean(xi_x*delta_q - eta_x*delta_xi_t)/(RMS(eta)*RMS(xi_x)).
    This matches momentum production of the supplied target RHS, not zero.
    Training labels are P128 M6 outputs; their missing high modes make this an
    approximation to the full-q M6 momentum target in the Bernoulli equation.
    The residual is dimensionless. T is a normalization horizon, not a
    trajectory prediction. Only predictions receive parameter gradients; no
    solver evaluation, trajectory differentiation, or new network call occurs.
    Returns the mean loss over selected rows and their count.
    """
    nx, dtype = eta.shape[-1], eta.dtype
    error, target = _centered_error(gxi_prediction, gxi_target)
    eta_hat, xi_hat = (
        jnp.fft.rfft(field, axis=-1, norm="forward").at[..., -1].set(0)
        for field in (eta, xi)
    )
    k_abs = jnp.abs(k[:nx // 2 + 1]).astype(dtype)
    eta_x, xi_x = (
        jnp.fft.irfft(1j * k_abs * spectrum, n=nx, norm="forward")
        for spectrum in (eta_hat, xi_hat)
    )
    # Cancellation-free difference of the two dealiased xi equations, on the doubled grid.
    padded = _spectral_upsample_real(jnp.stack((eta_x, xi_x, target, error), axis=1), 2 * nx)
    eta_x_padded, xi_x_padded, target_padded, error_padded = (
        padded[:, index] for index in range(4)
    )
    rhs_error = _spectral_truncate_real(
        error_padded * (target_padded + eta_x_padded * xi_x_padded + 0.5 * error_padded)
        / (1.0 + eta_x_padded**2), nx,
    )
    scale = jnp.sqrt(jnp.mean(eta**2, axis=-1) * jnp.mean(xi_x**2, axis=-1))
    selected = scale > 1e-30
    if sample_mask is not None:
        selected = selected & sample_mask
    residual = jnp.mean(xi_x * error - eta_x * rhs_error, axis=-1) / jnp.where(selected, scale, 1.0)
    residual = jnp.where(selected, horizon * residual, 0.0)
    squared = residual**2
    eps = jnp.asarray(charbonnier_eps, dtype=dtype)
    per_sample = squared / (jnp.sqrt(squared + eps**2) + eps)
    count = jnp.sum(selected.astype(dtype))
    return jnp.sum(per_sample) / jnp.maximum(count, 1.0), count


def compute_phase_drift_loss(
    eta: jax.Array,
    xi: jax.Array,
    gxi_prediction: jax.Array,
    gxi_target: jax.Array,
    depth: jax.Array,
    k: jax.Array,
    *,
    horizon: float = 1.0,
    k_max: float = 128.0,
    sample_mask: jax.Array | None = None,
    gravity: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Relative terminal elevation error from a smooth phase-speed error curve per direction, fitted to the DNO error.

    Each mode splits linearly into right- and left-going parts A_R, A_L = (eta_hat +- i (omega/g) xi_hat) / 2 with
    omega = sqrt(g k tanh(k h)). An error delta in eta_t (xi_t exact) forces both parts with delta_hat / 2, so
    delta_hat = 2 i r_d(k) A_d turns part d at the phase rate r_d(k). Per row, r_d(k) = a_d0 k + omega (a_d1 + a_d2
    k / k_max) (rigid translation, uniform and linearly varying relative G error) is least-squares fitted to
    delta_hat on 1 <= k <= k_max; a direction with < 5% of the band energy is not fitted (the absent side of a one-way
    wave holds only the linear split of bound harmonics). Per-mode phase errors flip sign from frame to frame; the
    smooth curve keeps the part that accumulates. Over the horizon T, per row:
        T sqrt(sum_{1 <= k <= k_max} sum_d |A_d|^2 r_d(k)^2) / ||eta - mean||
    Unsquared, so its gradient keeps its size as the error falls. Returns the mean over selected rows and their count.
    """
    nx, dtype = eta.shape[-1], eta.dtype
    error, _ = _centered_error(gxi_prediction, gxi_target)
    k_abs = jnp.abs(k[: nx // 2 + 1]).astype(dtype)
    eta_hat, xi_hat, error_hat = (jnp.fft.rfft(field, axis=-1, norm="forward") for field in (eta, xi, error))
    band = (k_abs >= 1.0) & (k_abs <= k_max)
    omega = jnp.sqrt(gravity * k_abs * jnp.tanh(k_abs * depth[:, None]))
    parts = jnp.stack([jnp.where(band, eta_hat + sign * 1j * (omega / gravity) * xi_hat, 0.0) / 2
                       for sign in (1.0, -1.0)], axis=1)  # (B, 2, nk)
    share = jnp.sum(jnp.abs(parts) ** 2, axis=-1)
    fitted = share > 0.05 * jnp.sum(share, axis=-1, keepdims=True)
    basis = jnp.stack(jnp.broadcast_arrays(k_abs, omega, omega * k_abs / k_max), axis=1)  # (B, 3, nk)
    columns = jnp.where(fitted[:, :, None, None], 2j * basis[:, None] * parts[:, :, None], 0.0)
    columns = columns.reshape(eta.shape[0], 6, -1)
    gram = jnp.real(jnp.einsum("bik,bjk->bij", jnp.conj(columns), columns))
    rhs = jnp.real(jnp.einsum("bik,bk->bi", jnp.conj(columns), error_hat))
    # Column-normalized ridge; an unfitted direction's coefficients solve to zero.
    unfitted = ~jnp.repeat(fitted, 3, axis=-1)
    scale = 1.0 / jnp.sqrt(jnp.diagonal(gram, axis1=1, axis2=2) + unfitted.astype(dtype))
    normalized = scale[:, :, None] * gram * scale[:, None, :] + jnp.eye(6, dtype=dtype) * jnp.where(
        unfitted, 1.0, 1e-4)[:, None, :]
    coefficients = scale * jnp.linalg.solve(normalized, (scale * rhs)[..., None])[..., 0]
    rates = jnp.einsum("bdj,bjk->bdk", coefficients.reshape(-1, 2, 3), basis)
    drift = jnp.sum(jnp.abs(parts) ** 2 * rates**2, axis=(1, 2))
    eta_energy = jnp.sum(jnp.where(k_abs >= 1.0, jnp.abs(eta_hat) ** 2, 0.0), axis=-1)
    selected = eta_energy > 1e-20
    if sample_mask is not None:
        selected = selected & sample_mask
    per_sample = horizon * jnp.sqrt(drift / jnp.where(selected, eta_energy, 1.0) + 1e-30)
    count = jnp.sum(selected.astype(dtype))
    return jnp.sum(jnp.where(selected, per_sample, 0.0)) / jnp.maximum(count, 1.0), count


def compute_translation_tangent_loss(
    eta: jax.Array,
    gxi_prediction: jax.Array,
    gxi_target: jax.Array,
    depth: jax.Array,
    k: jax.Array,
    *,
    sample_mask: jax.Array | None = None,
    smoothing_scale: float = 1.0,
    denominator_eps: float = 1e-3,
    gravity: float = 1.0,
) -> tuple[jax.Array, jax.Array]:
    """Return the translation loss and count of selected nonflat samples.

    An optional boolean ``sample_mask`` selects which batch rows contribute.

    At each location, a periodic Gaussian window defines the least-squares
    coefficient of ``gxi_prediction - gxi_target`` along ``eta_x`` after each
    DNO output is projected to zero spatial mean, matching rollout semantics.
    Dividing that coefficient by ``sqrt(g h)`` gives a dimensionless error
    without the singular inverse fitted-speed weighting of a global
    traveling-wave fit.
    """
    dtype = eta.dtype
    eta_hat = jnp.fft.fft(eta, axis=-1)
    eta_x = jnp.real(jnp.fft.ifft(1j * k[None, :] * eta_hat, axis=-1)).astype(dtype)
    error, _ = _centered_error(gxi_prediction, gxi_target)
    fields = jnp.stack((eta_x * error, eta_x**2), axis=1)
    k_rfft = jnp.abs(k[: eta.shape[-1] // 2 + 1])
    sigma = jnp.asarray(smoothing_scale, dtype=fields.dtype) * depth
    multiplier = jnp.exp(-0.5 * (sigma[:, None] * k_rfft[None, :]) ** 2)
    fields_hat = jnp.fft.rfft(fields, axis=-1)
    smoothed = jnp.fft.irfft(
        fields_hat * multiplier[:, None, :], n=fields.shape[-1], axis=-1
    ).astype(fields.dtype)
    local_cross = smoothed[:, 0]
    local_energy = jnp.maximum(smoothed[:, 1], 0.0)
    peak_energy = jnp.max(local_energy, axis=-1)
    energy_floor = jnp.asarray(denominator_eps, dtype=dtype) * peak_energy[:, None]
    local_speed_error = -local_cross / (
        local_energy + energy_floor + jnp.asarray(1e-30, dtype=dtype)
    )
    physical_speed = jnp.sqrt(
        jnp.asarray(gravity, dtype=dtype)
        * jnp.maximum(depth, jnp.asarray(1e-12, dtype=dtype))
    )
    local_relative_error = jnp.abs(local_speed_error) / physical_speed[:, None]
    local_weight = local_energy / (
        jnp.sum(local_energy, axis=-1, keepdims=True) + jnp.asarray(1e-30, dtype=dtype)
    )
    per_sample_loss = jnp.sum(
        local_weight * local_relative_error**2,
        axis=-1,
    )
    selected = peak_energy > jnp.asarray(1e-20, dtype=dtype)
    if sample_mask is not None:
        selected = selected & sample_mask
    selected = selected.astype(dtype)
    selected_count = jnp.sum(selected)
    loss = jnp.sum(selected * per_sample_loss) / jnp.maximum(selected_count, 1.0)
    return loss, selected_count
