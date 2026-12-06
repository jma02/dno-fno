"""CraigSulemDNO's depth-multiplier MLPs through the fused CUDA kernels in fused_multiplier.cu.

All MLPs (each block's m_shared, then each nested block's m_inner) run in one launch per pass. The result and its
gradients in the parameters and features agree with the Flax/XLA path to float32 rounding.
"""
from __future__ import annotations

import ctypes as ct
import os
import subprocess
from functools import cache
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

SOURCE = Path(__file__).with_name("fused_multiplier.cu")
LIBRARY = Path(__file__).with_name("build") / "fused_multiplier.so"
NVCC = "/usr/local/cuda-12.9/bin/nvcc"
HIDDEN, FEATURES, OUTPUTS = 320, 4, 4
WGRAD_SPLITS = 8  # row chunks of the weight-gradient kernel, summed afterwards
# w0 [mlps, 4, H], b0 [mlps, H], w [layers, mlps, H, H], b [layers, mlps, H], wo [mlps, H, 4], bo [mlps, 4]
Stacked = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]


@cache
def register() -> None:
    """Build the kernels for the local GPUs when the source is newer than the library, then register them."""
    if not LIBRARY.exists() or LIBRARY.stat().st_mtime < SOURCE.stat().st_mtime:
        LIBRARY.parent.mkdir(exist_ok=True)
        building = LIBRARY.with_suffix(f".{os.getpid()}.so")
        subprocess.run([NVCC, "-std=c++17", "-O3", "-arch=native", "--shared", "-Xcompiler", "-fPIC",
                        "-diag-suppress", "940,2473", f"-I{jax.ffi.include_dir()}", str(SOURCE), "-o", str(building)],
                       check=True)
        building.replace(LIBRARY)
    module = ct.CDLL(str(LIBRARY))
    for name in ("dno_mlp_forward", "dno_mlp_forward_saving", "dno_mlp_backward", "dno_mlp_wgrad"):
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(getattr(module, name)), platform="CUDA")


def _sizes(x: jax.Array, w: jax.Array) -> tuple[int, int, int]:
    return x.shape[0], w.shape[1], w.shape[0]  # rows, mlps, residual layers


@jax.custom_vjp
def _fused(x: jax.Array, params: Stacked, valid: jax.Array) -> jax.Array:
    rows, mlps, _ = _sizes(x, params[2])
    return jax.ffi.ffi_call("dno_mlp_forward", jax.ShapeDtypeStruct((rows, mlps, OUTPUTS), jnp.float32))(
        x, *params, valid)


def _forward(x: jax.Array, params: Stacked, valid: jax.Array) -> tuple[jax.Array, tuple[Any, ...]]:
    rows, mlps, layers = _sizes(x, params[2])
    activations = jax.ShapeDtypeStruct((layers, mlps, rows, HIDDEN), jnp.float32)
    out, h_in, h_last, t = jax.ffi.ffi_call("dno_mlp_forward_saving", (
        jax.ShapeDtypeStruct((rows, mlps, OUTPUTS), jnp.float32), activations,
        jax.ShapeDtypeStruct((mlps, rows, HIDDEN), jnp.float32), activations,
    ))(x, *params, valid)
    return out, (x, params, valid, h_in, h_last, t)


def _backward(residuals: tuple[Any, ...], gout: jax.Array) -> tuple[jax.Array, Stacked, None]:
    x, (w0, _, w, _, wo, _), valid, h_in, h_last, t = residuals
    rows, mlps, layers = _sizes(x, w)
    dz_res, dz_first, dx = jax.ffi.ffi_call("dno_mlp_backward", (
        jax.ShapeDtypeStruct((layers, mlps, rows, HIDDEN), jnp.float32),
        jax.ShapeDtypeStruct((mlps, rows, HIDDEN), jnp.float32),
        jax.ShapeDtypeStruct((mlps, rows, FEATURES), jnp.float32),
    ))(gout, w0, jnp.swapaxes(w, -1, -2), wo, h_in, t, valid)
    dw, db = jax.ffi.ffi_call("dno_mlp_wgrad", (
        jax.ShapeDtypeStruct((WGRAD_SPLITS, layers, mlps, HIDDEN, HIDDEN), jnp.float32),
        jax.ShapeDtypeStruct((WGRAD_SPLITS, layers, mlps, HIDDEN), jnp.float32),
    ))(h_in, dz_res, valid)
    highest = jax.lax.Precision.HIGHEST
    return dx.sum(axis=0), (
        jnp.einsum("rf,mrn->mfn", x, dz_first, precision=highest), dz_first.sum(axis=1),
        dw.sum(axis=0), db.sum(axis=0),
        jnp.einsum("mrk,rmo->mko", h_last, gout, precision=highest), gout.sum(axis=0),
    ), None


_fused.defvjp(_forward, _backward)


def fused_multipliers(mlps: list[dict[str, Any]], features: jax.Array, valid_rows: jax.Array | None = None) -> jax.Array:
    """Evaluate DepthAwareMultiplier parameter sets (residual, no FiLM, width 320, 4 branches) on float32 features
    [rows, 4]; returns [rows, len(mlps) * 4] with each MLP's 4 branches in order. Rows at or past valid_rows (a traced
    count, default all) are padding: whole 64-row tiles of them are skipped, so their outputs must go unused."""
    hidden = sorted((name for name in mlps[0] if name.startswith("hidden_")), key=lambda name: int(name[7:]))
    params = (
        jnp.stack([p["hidden"]["kernel"] for p in mlps]), jnp.stack([p["hidden"]["bias"] for p in mlps]),
        jnp.stack([jnp.stack([p[name]["kernel"] for p in mlps]) for name in hidden]),
        jnp.stack([jnp.stack([p[name]["bias"] for p in mlps]) for name in hidden]),
        jnp.stack([p["out"]["kernel"] for p in mlps]), jnp.stack([p["out"]["bias"] for p in mlps]),
    )
    valid = jnp.reshape(features.shape[0] if valid_rows is None else valid_rows, (1,)).astype(jnp.int32)
    return _fused(features, params, valid).reshape(features.shape[0], -1)
