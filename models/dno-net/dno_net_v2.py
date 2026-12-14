"""Craig-Sulem neural DNO: the analytic G0+G1 baseline plus a learned tied-filter correction.

Here eta is surface elevation, xi is surface velocity potential and h is the true depth.
Ordinary branches apply M[phi(eta) * M[xi]] and nested branches apply gamma M[eta N[eta M[xi]]],
where M and N are real depth-dependent Fourier multipliers. Using the same filter M on both sides
keeps the correction self-adjoint and linear in xi; the lift f * tanh(f) of the surface features
starts it at order eta^2, one order above the analytic G0+G1.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import linen as nn

LOG_DEPTH_SCALE = 5.0  # log h runs from about -4.8 (shallowest JONSWAP/TMA depth, ~0.008) to log(h_clip_max) = 1.6
FILM_EMBED = 32  # Width of the depth embedding behind the multiplier networks' FiLM layers.
TABLE_MIN_DEPTH = 0.008
TABLE_COUNT = 129


def spline_filters(tables: jax.Array, log_depth: jax.Array, h_clip_max: float) -> jax.Array:
    """Evaluate four local cubic B-spline coefficients per depth, in shared then inner branch order."""
    last = tables.shape[0] - 1
    lo, hi = jnp.log(TABLE_MIN_DEPTH), jnp.log(h_clip_max)
    x = jnp.clip((log_depth.reshape(-1, 1) - lo) * (last / (hi - lo)), 0, last)
    # Not-a-knot interpolation omits the second and penultimate grid points.
    knots = jnp.array([0] * 4 + list(range(2, last - 1)) + [last] * 4, dtype=x.dtype)
    first = jnp.clip(jnp.floor(x).astype(jnp.int32) - 1, 0, last - 3)
    weights = jnp.ones_like(x)
    for degree in range(1, 4):
        i = first + 4 - degree + jnp.arange(degree)
        right = (x - knots[i]) / (knots[i + degree] - knots[i])
        weights = (jnp.pad(weights * (1 - right), ((0, 0), (0, 1)))
                   + jnp.pad(weights * right, ((0, 0), (1, 0))))
    local = tables[first + jnp.arange(4)]
    return jnp.sum(weights.astype(tables.dtype)[..., None, None] * local, axis=1)


def multiplier_features(log_h: jnp.ndarray, n_freq: int, domain_length: float, scaled_inputs: bool) -> jnp.ndarray:
    """Inputs of the multiplier networks at every wavenumber: (batch, frequency, 4) from clipped log depth (batch, 1)."""
    h = jnp.exp(log_h)
    k = (2.0 * jnp.pi / domain_length) * jnp.arange(n_freq)
    k, h = jnp.broadcast_arrays(k[None, :], h)
    kh = h * k
    if scaled_inputs:
        log_k_max = jnp.log1p(2.0 * jnp.pi / domain_length * (n_freq - 1))
        return jnp.stack([jnp.log1p(k) / log_k_max, jnp.log(h) / LOG_DEPTH_SCALE, jnp.tanh(kh),
                          jnp.log1p(k * jnp.tanh(kh)) / log_k_max], axis=-1)
    return jnp.stack([k, h, jnp.tanh(kh), k * jnp.tanh(kh)], axis=-1)


class DepthAwareMultiplier(nn.Module):
    """Learn a real Fourier multiplier for each wavenumber and branch.

    Depth is log(h), shaped (batch, 1); output is (batch, frequency, branch).
    """
    out_channels: int
    domain_length: float
    h_clip_max: float
    hidden: int
    layers: int = 1  # tanh hidden layers; extra layers after the first are named hidden_1, hidden_2, ...
    residual: bool = False  # extra layers add their tanh output to their input
    # Raw k and k tanh(kh) reach the hundreds and saturate the first tanh layer, leaving depth almost no say;
    # scaled inputs keep every feature of order one.
    scaled_inputs: bool = False
    # FiLM: depth also scales and shifts every hidden layer's pre-activation, so it can reshape the network's response
    # to k instead of entering as one input feature. Zero-initialized, so the network starts as it would without it.
    depth_film: bool = False

    @nn.compact
    def __call__(self, depth: jnp.ndarray, n_freq: int) -> jnp.ndarray:
        log_h = jnp.minimum(depth, jnp.log(self.h_clip_max))
        features = multiplier_features(log_h, n_freq, self.domain_length, self.scaled_inputs)
        # Random biases spread the embedding's tanh units over the depth range; zero biases would make every unit odd
        # in log h about h = 1.
        embedding = nn.tanh(nn.Dense(FILM_EMBED, name="film_embed", bias_init=nn.initializers.normal(1.0))(
            log_h / LOG_DEPTH_SCALE))[..., None, :] if self.depth_film else None
        hidden = features
        for layer in range(self.layers):
            pre = nn.Dense(self.hidden, name=f"hidden_{layer}" if layer else "hidden")(hidden)
            if embedding is not None:
                scale, shift = jnp.split(nn.Dense(
                    2 * self.hidden, name=f"film_{layer}", kernel_init=nn.initializers.zeros,
                )(embedding), 2, axis=-1)
                pre = pre * (1.0 + scale) + shift
            step = nn.tanh(pre)
            hidden = hidden + step if self.residual and layer else step
        return nn.Dense(self.out_channels, name="out", kernel_init=nn.initializers.lecun_normal())(hidden)


class CraigSulemBlock(nn.Module):
    """Sum tied-filter branches; a nested block puts a second filter between two eta factors."""
    n_branches: int
    domain_length: float
    h_clip_max: float
    mult_hidden: int
    nested: bool = False
    mult_layers: int = 1
    mult_residual: bool = False
    mult_scaled_inputs: bool = False
    mult_depth_film: bool = False

    @nn.compact
    def __call__(
        self, eta_features: jnp.ndarray, xi_phys: jnp.ndarray, depth: jnp.ndarray, *, eta_norm: jnp.ndarray,
        multiplier: jax.Array | None = None, inner_multiplier: jax.Array | None = None,
    ) -> jnp.ndarray:
        grid_size = eta_features.shape[1]
        n_freq = grid_size // 2 + 1
        if multiplier is None:
            multiplier = DepthAwareMultiplier(
                self.n_branches, self.domain_length, self.h_clip_max, self.mult_hidden, self.mult_layers, self.mult_residual,
                self.mult_scaled_inputs, self.mult_depth_film, name="m_shared",
            )(depth, n_freq)
        xi_hat = jnp.fft.rfft(xi_phys, axis=-1, norm="forward")
        filtered_xi = jnp.fft.irfft(multiplier * xi_hat[..., None], n=grid_size, axis=1, norm="forward")
        if self.nested:
            if inner_multiplier is None:
                inner_multiplier = DepthAwareMultiplier(
                    self.n_branches, self.domain_length, self.h_clip_max, self.mult_hidden, self.mult_layers,
                    self.mult_residual, self.mult_scaled_inputs, self.mult_depth_film, name="m_inner",
                )(depth, n_freq)
            surface = eta_norm[..., None]
            inner_hat = jnp.fft.rfft(surface * filtered_xi, axis=1, norm="forward")
            inner_field = jnp.fft.irfft(inner_multiplier * inner_hat, n=grid_size, axis=1, norm="forward")
            gamma = self.param("gamma", nn.initializers.zeros, (self.n_branches,), jnp.float32)
            weighted_xi = gamma * surface * inner_field
        else:
            # Zero-initialized, so the learned correction starts at zero.
            spatial_weights = nn.Dense(
                self.n_branches, name="phi_proj", kernel_init=nn.initializers.zeros, use_bias=False,
            )(eta_features)
            weighted_xi = spatial_weights * filtered_xi
        weighted_xi_hat = jnp.fft.rfft(weighted_xi, axis=1, norm="forward")
        correction_hat = jnp.sum(multiplier * weighted_xi_hat, axis=-1)
        return jnp.fft.irfft(correction_hat, n=grid_size, axis=-1, norm="forward")


class CraigSulemDNO(nn.Module):
    """Learn the DNO remainder above the analytic Craig-Sulem G0+G1 at the true depth."""
    width: int                        # Each shared eta layer has width // 2 channels.
    surface_feature_scales: tuple[float, ...]  # Fixed training RMS of each surface feature.
    n_blocks: int = 4                 # Groups of parallel branches, summed together.
    latent: int = 64                  # Branches per group.
    nested_blocks: int = 0            # Replace this many final groups with M eta N eta M.
    n_polys: int = 3                  # eta, eta^2, eta^3
    surface_context_width: int = 8    # Channels of the narrow nonlocal surface encoder.
    mult_hidden: int = 32             # Hidden channels in each multiplier network.
    mult_layers: int = 1              # Hidden layers in each multiplier network.
    mult_residual: bool = False       # Residual connections between multiplier hidden layers.
    mult_scaled_inputs: bool = False  # Multiplier inputs of order one (see DepthAwareMultiplier).
    mult_depth_film: bool = False     # Depth FiLM on the multiplier hidden layers (see DepthAwareMultiplier).
    context_hidden: int = 8           # Hidden channels of the depth-conditioned context filter.

    domain_length: float = 2 * jnp.pi
    # Multiply normalized inputs/outputs by these scales to get physical units.
    xi_scale: float = 1.0
    eta_scale: float = 1.0
    target_scale: float = 1.0
    h_clip_max: float = 5.0           # Learned filters see depth clipped here; the baseline does not.
    depth_tables: bool = False
    g0_fp64: bool = False

    def _g0_apply(
        self, x_phys: jnp.ndarray, h: jnp.ndarray, grid_size: int,
    ) -> jnp.ndarray:
        """Apply the flat-surface DNO by multiplying Fourier modes by k * tanh(h*k)."""
        k = (2.0 * jnp.pi / self.domain_length) * jnp.arange(grid_size // 2 + 1)
        g0 = k[None, :] * jnp.tanh(h * k[None, :])
        x_fft = jnp.fft.rfft(x_phys, axis=-1)
        return jnp.fft.irfft(g0 * x_fft, n=grid_size, axis=-1)

    def _linear_baseline(self, xi_norm: jnp.ndarray, depth: jnp.ndarray) -> jnp.ndarray:
        grid_size = xi_norm.shape[1]
        xi_phys = xi_norm * self.xi_scale
        h = jnp.exp(depth)
        if self.g0_fp64:
            # Promote only the standalone G0, on the same physical inputs as G1.
            xi_phys, h = xi_phys.astype(jnp.float64), h.astype(jnp.float64)
        return (self._g0_apply(xi_phys, h, grid_size) / self.target_scale).astype(xi_norm.dtype)

    def _g1_baseline(
        self, eta_norm: jnp.ndarray, xi_norm: jnp.ndarray, depth: jnp.ndarray,
    ) -> jnp.ndarray:
        """G1 = -G0(eta * G0(xi)) - dx(eta * dx(xi)), divided by target_scale.

        Use physical inputs and float64 to reduce FFT roundoff; return the input dtype.
        """
        grid_size = xi_norm.shape[1]
        eta_phys = (eta_norm * self.eta_scale).astype(jnp.float64)
        xi_phys = (xi_norm * self.xi_scale).astype(jnp.float64)
        h = jnp.exp(depth).astype(jnp.float64)

        k = (2.0 * jnp.pi / self.domain_length) * jnp.arange(
            grid_size // 2 + 1, dtype=jnp.float64,
        )

        g0_xi = self._g0_apply(xi_phys, h, grid_size)
        g0_mult = k[None, :] * jnp.tanh(h * k[None, :])
        g0_term_hat = -g0_mult * jnp.fft.rfft(eta_phys * g0_xi, axis=-1)
        g0_term = jnp.fft.irfft(g0_term_hat, n=grid_size, axis=-1)

        dx_xi = jnp.fft.irfft(
            1j * k[None, :] * jnp.fft.rfft(xi_phys, axis=-1),
            n=grid_size, axis=-1,
        )
        dx_term_hat = -(1j * k)[None, :] * jnp.fft.rfft(eta_phys * dx_xi, axis=-1)
        dx_term = jnp.fft.irfft(dx_term_hat, n=grid_size, axis=-1)

        return ((g0_term + dx_term) / self.target_scale).astype(xi_norm.dtype)

    @nn.compact
    def __call__(
        self, inputs: jnp.ndarray, depth: jnp.ndarray, *, return_baseline: bool = False,
    ) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
        # Inputs: (batch, grid, 2) normalized [eta, xi]; depth: (batch, 1) log(h).
        batch_size, grid_size, _ = inputs.shape
        clipped_log_depth = jnp.minimum(depth, jnp.log(self.h_clip_max))

        eta_norm, xi_norm = inputs[..., 0], inputs[..., 1]
        xi_phys = xi_norm * self.xi_scale

        baseline = self._linear_baseline(xi_norm, depth) + self._g1_baseline(eta_norm, xi_norm, depth)

        # Surface features: eta powers, then the first, second and half derivatives and the Hilbert transform,
        # each divided by its training RMS.
        k_arr = (2.0 * jnp.pi / self.domain_length) * jnp.arange(grid_size // 2 + 1, dtype=eta_norm.dtype)
        k_op = k_arr[None, :]
        eta_hat = jnp.fft.rfft(eta_norm, axis=-1)
        derivatives = [
            jnp.fft.irfft(multiplier * eta_hat, n=grid_size, axis=-1)
            for multiplier in (1j * k_op, -(k_op ** 2), jnp.sqrt(k_op),
                               -1j * jnp.sign(k_arr).astype(eta_hat.dtype)[None, :])
        ]
        eta_features = jnp.stack([eta_norm ** p for p in range(1, self.n_polys + 1)] + derivatives, axis=-1)
        eta_features = eta_features / jnp.asarray(self.surface_feature_scales, dtype=eta_features.dtype)

        # Bias-free trunk, so zero eta gives zero features. A narrow context path between the two layers
        # mixes nonlocally through a bounded depth-conditioned Fourier filter.
        eta_features = nn.gelu(nn.Dense(self.width // 2, name="eta_feat_proj", use_bias=False)(eta_features))
        context = nn.Dense(self.surface_context_width, name="eta_context_in", use_bias=False)(eta_features)
        context_k, context_log_h = jnp.broadcast_arrays(k_op, clipped_log_depth)
        conditioning = jnp.stack((
            jnp.log1p(context_k), context_log_h, jnp.tanh(jnp.exp(context_log_h) * context_k),
        ), axis=-1)
        context_hidden = nn.tanh(nn.Dense(self.context_hidden, name="eta_context_hidden")(conditioning))
        context_multiplier = 0.1 * nn.tanh(nn.Dense(
            self.surface_context_width, name="eta_context_out",
        )(context_hidden))
        context = jnp.fft.irfft(context_multiplier * jnp.fft.rfft(context, axis=1), n=grid_size, axis=1)
        eta_features = eta_features + nn.Dense(self.width // 2, name="eta_context_expand", use_bias=False)(context)
        eta_features = nn.gelu(nn.Dense(self.width // 2, name="eta_feat_mix", use_bias=False)(eta_features))
        # Quadratic onset preserves the analytic G0 and G1 terms.
        eta_features = eta_features * jnp.tanh(eta_features)

        # Sum parallel correction groups; nested eta factors keep the raw training-RMS scaling.
        correction = jnp.zeros((batch_size, grid_size), dtype=xi_phys.dtype)
        nested_surface = eta_norm / self.surface_feature_scales[0]
        bank = None
        if self.depth_tables:
            def init_tables(key: jax.Array, shape: tuple[int, int, int]) -> jax.Array:
                # Start with smooth random filters. Each coefficient then trains independently.
                log_h = jnp.linspace(jnp.log(TABLE_MIN_DEPTH), jnp.log(self.h_clip_max), shape[0])[:, None]
                features = multiplier_features(log_h, shape[1], self.domain_length, True)
                return features.astype(jnp.float32) @ jax.random.normal(key, (4, shape[2]), dtype=jnp.float32)

            shape = (TABLE_COUNT, grid_size // 2 + 1, (self.n_blocks + self.nested_blocks) * self.latent)
            tables = self.param("depth_tables", init_tables, shape)
            bank = spline_filters(tables, clipped_log_depth, self.h_clip_max)
        for block_idx in range(self.n_blocks):
            nested = block_idx >= self.n_blocks - self.nested_blocks
            start = block_idx * self.latent
            inner = start + self.nested_blocks * self.latent
            correction = correction + CraigSulemBlock(
                n_branches=self.latent,
                domain_length=self.domain_length,
                h_clip_max=self.h_clip_max,
                mult_hidden=self.mult_hidden,
                mult_layers=self.mult_layers,
                mult_residual=self.mult_residual,
                mult_scaled_inputs=self.mult_scaled_inputs,
                mult_depth_film=self.mult_depth_film,
                nested=nested,
                name=f"cs_block_{block_idx}",
            )(eta_features, xi_phys, clipped_log_depth, eta_norm=nested_surface,
              multiplier=bank[..., start:start + self.latent] if bank is not None else None,
              inner_multiplier=bank[..., inner:inner + self.latent] if bank is not None and nested else None)

        # Divide by sqrt(total branches), then convert to the target's normalized units.
        correction = correction / float(self.n_blocks * self.latent) ** 0.5
        correction = correction / self.target_scale
        prediction = (baseline + correction)[..., None]
        if return_baseline:
            return prediction, baseline[..., None]
        return prediction
