from importlib import import_module
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from dno_net_v2 import CraigSulemDNO
from solver.gen_data.pipeline.dno_target import compute_dno_target
from solver.gen_data.pipeline.types import PhysicalFamilyId

trainer = import_module("1d_dno_fno_jax_ema_grad")


def test_training_projects_physical_inputs_and_retains_full_label_band() -> None:
    nx, length = 1024, 2 * np.pi
    x = jnp.arange(nx, dtype=jnp.float64)[None, :] * (length / nx)
    depth = jnp.array([[0.006387123456]], dtype=jnp.float64)
    # A constant offset in xi makes premature FP32 centering visible. G1 mixes
    # modes 3 and 128 into mode 131 despite the cutoff on the input state.
    eta = (0.001 * jnp.cos(128 * x) + 0.0002 * jnp.cos(193 * x)).astype(jnp.float32)
    xi = (0.008 + 0.031 * jnp.sin(3 * x) + 0.0001 * jnp.sin(128 * x)
          + 0.003 * jnp.cos(239 * x)).astype(jnp.float32)
    _, _, label = compute_dno_target(
        eta, xi, depth, nx=nx, length=length, dno_order=1, pad_factor=8,
        maximum_wavenumber=128.0, project_output=False,
    )
    spectrum = jnp.fft.rfft(label)[0]
    assert abs(spectrum[131]) > 0.1 * jnp.linalg.norm(spectrum)

    args = trainer.build_parser().parse_args([
        "--dataset", "unused", "--model", "cs_dno", "--norm", "scale", "--data_k_max", "384",
    ])
    model = CraigSulemDNO(width=8, n_blocks=1, latent=2, mult_hidden=4, surface_feature_scales=(1.,) * 7,
                          eta_scale=0.13, xi_scale=0.09, target_scale=0.19)
    stats = {"feature_absmax": [model.eta_scale, model.xi_scale], "target_absmax": model.target_scale}
    params = model.init(jax.random.key(0), jnp.zeros((1, nx, 2), jnp.float32), jnp.zeros((1, 1), jnp.float32))["params"]
    components = trainer.build_loss_function(args, trainer.build_apply_model(model), nx, length, stats, jnp.float32)

    def loss(p: dict[str, Any], target: jax.Array) -> jax.Array:
        return components(p, eta, xi, target.astype(jnp.float32), depth, jnp.array([PhysicalFamilyId.TANAKA]))[0]

    # At initialization the learned correction vanishes, so the label fits to FP32 roundoff.
    evaluate = jax.jit(jax.value_and_grad(loss))
    assert evaluate(params, label)[0] < 4e-7
    assert evaluate(params, label + 0.001 * jnp.sin(385 * x))[0] < 4e-7
    error, gradient = evaluate(params, label + 0.001 * jnp.sin(384 * x))
    assert error > 0.01
    assert 0 < optax.global_norm(gradient) < np.inf
