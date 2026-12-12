"""Check the CUDA backward pass against autodiff through the same residual MLP."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fused_multiplier import HIDDEN, Stacked, _fused, register


def test_fused_multiplier_gradients_with_partial_and_padded_tiles() -> None:
    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA")
    register()
    rng = np.random.default_rng(0)
    shapes = [(2, 4, HIDDEN), (2, HIDDEN), (2, 2, HIDDEN, HIDDEN), (2, 2, HIDDEN), (2, HIDDEN, 4), (2, 4)]
    params = tuple(jnp.asarray(rng.normal(0, 0.05, shape), jnp.float32) for shape in shapes)
    rows, valid = 387, 258
    x = jnp.asarray(rng.normal(size=(rows, 4)), jnp.float32)
    probe = jnp.asarray(rng.normal(size=(valid, 2, 4)), jnp.float32)

    def objective(features: jax.Array, weights: Stacked, *, fused: bool) -> jax.Array:
        if fused:
            y = _fused(features, weights, jnp.int32(valid))[:valid]
        else:
            w0, b0, w, b, wo, bo = weights
            h = jnp.tanh(features[:valid] @ w0 + b0[:, None])
            for weight, bias in zip(w, b):
                h = h + jnp.tanh(h @ weight + bias[:, None])
            y = jnp.swapaxes(h @ wo + bo[:, None], 0, 1)
        return jnp.sum(probe * y)

    with jax.default_matmul_precision("highest"):
        grad = jax.grad(objective, argnums=(0, 1))
        actual = grad(x, params, fused=True)
        expected = grad(x, params, fused=False)
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        assert np.linalg.norm(a - b) <= 1e-5 * np.linalg.norm(b)
