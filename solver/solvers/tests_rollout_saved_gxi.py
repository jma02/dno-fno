"""CPU regression test for the saved rollout DNO field.

Run directly; pytest is not required:

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES='' \
      .venv/bin/python solver/solvers/tests_rollout_saved_gxi.py
"""

from __future__ import annotations

from functools import partial
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("JAX_ENABLE_X64", "True")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scripts.benchmark_surrogate_rhs import rollout_if_trial  # noqa: E402
from solver.evals.model_rollout import rollout_surrogate  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval, multiply  # noqa: E402
from solver.solvers.time_integrator import (  # noqa: E402
    State,
    apply_lowpass,
    linear_dno_action,
    make_solver_params,
    rollout,
    spectral_dx,
)

jax.config.update("jax_enable_x64", True)


def test_saved_gxi_respects_rollout_lowpass() -> None:
    nx = 64
    length = 2.0 * np.pi
    x = length * jnp.arange(nx) / nx
    params = make_solver_params(
        nx=nx,
        length=length,
        depth=1.0,
        dno_order=0,
        pad_factor=1,
        filter_fraction=0.25,
    )
    initial_state = State(
        eta=jnp.zeros((2, nx)),
        xi=jnp.stack(
            (
                jnp.cos(3.0 * x) + 0.2 * jnp.cos(20.0 * x),
                jnp.sin(5.0 * x) + 0.1 * jnp.sin(18.0 * x),
            )
        ),
    )

    raw_gxi = dno_series_eval(
        initial_state.eta,
        initial_state.xi,
        params.k,
        params.depth,
        params.dno_order,
        pad_factor=params.pad_factor,
    )
    expected = apply_lowpass(raw_gxi, params.k, params.filter_fraction)
    result = rollout(
        initial_state,
        jnp.asarray([0.0]),
        params,
        save_gxi=True,
    )

    np.testing.assert_allclose(
        np.asarray(result["gxi"][0]), np.asarray(expected), atol=1e-12
    )
    assert float(jnp.linalg.norm(raw_gxi - expected)) > 1.0


def test_classical_predictor_matches_reference_states_and_saved_gxi() -> None:
    nx, length = 32, 2.0 * np.pi
    params = make_solver_params(nx, length, 0.2, dno_order=1, pad_factor=2, filter_fraction=0.25)
    x = length * jnp.arange(nx)[None, :] / nx
    # G1 produces mode 5 from two resolved inputs. It must reach Bernoulli,
    # but it is outside the saved field's cutoff at mode 4.
    initial = State(0.02 * jnp.cos(3 * x), 0.03 * jnp.sin(2 * x))
    times = jnp.array([0.0, 0.01, 0.02])
    predict = partial(dno_series_eval, k=params.k, depth=params.depth,
                      order=params.dno_order, pad_factor=params.pad_factor)
    reference = rollout(initial, times, params, implicit_iterations=4, zero_mean_xi=True)
    fast = partial(rollout_if_trial, initial, times, params=params, predict_gxi=predict,
                   substeps=1, carry_spectral=True, local_if=True)
    for result in (rollout_surrogate(initial, times, params, predict, substeps=1),
                   fast(), fast(batch_saved_dno=True)):
        for field in ("eta", "xi", "gxi"):
            np.testing.assert_allclose(result[field], reference[field], rtol=1e-12, atol=1e-14)


def test_batched_first_order_matches_g0_g1_identity() -> None:
    nx = 64
    x = 2.0 * jnp.pi * jnp.arange(nx) / nx
    eta = jnp.stack((0.02 * jnp.cos(3 * x), 0.01 * jnp.sin(5 * x)))
    xi = jnp.stack((0.03 * jnp.sin(4 * x), 0.02 * jnp.cos(7 * x)))
    params = make_solver_params(nx, 2.0 * np.pi, jnp.asarray([0.3, 2.0])[:, None])
    flat = linear_dno_action(xi, params.g0)
    for padding in (1, 2, 8):
        expected = flat - linear_dno_action(multiply(eta, flat, nx, padding), params.g0)
        expected -= spectral_dx(multiply(eta, spectral_dx(xi, params.k), nx, padding), params.k)
        actual = dno_series_eval(eta, xi, params.k, params.depth, 1, padding)
        np.testing.assert_allclose(actual, expected, atol=2e-13, rtol=2e-12)


def test_double_padding_resolves_projected_m6_products() -> None:
    nx = 64
    x = 2.0 * jnp.pi * jnp.arange(nx) / nx
    # Inputs lie in the state band. Higher powers reach and cross the Nyquist mode.
    eta = jnp.stack((0.02 * jnp.cos(7 * x), 0.03 * jnp.cos(8 * x)))
    xi = jnp.stack((0.03 * jnp.sin(8 * x), 0.02 * jnp.sin(7 * x)))
    params = make_solver_params(nx, 2.0 * np.pi, jnp.asarray([0.1, 5.0])[:, None])
    terms = partial(dno_series_eval, eta, xi, params.k, params.depth, 6, return_terms=True)
    reference = terms(8)
    np.testing.assert_allclose(terms(2), reference, atol=2e-14, rtol=2e-12)
    assert np.max(np.abs(terms(1) - reference)) > 1e-6


def main() -> None:
    test_saved_gxi_respects_rollout_lowpass()
    print("[PASS] saved gxi respects the rollout low-pass")
    test_classical_predictor_matches_reference_states_and_saved_gxi()
    print("[PASS] surrogate states and saved gxi match the classical predictor")
    test_batched_first_order_matches_g0_g1_identity()
    print("[PASS] batched first order matches the G0+G1 identity at three padding factors")
    test_double_padding_resolves_projected_m6_products()
    print("[PASS] double padding resolves all projected M6 products")


if __name__ == "__main__":
    main()
