"""Optimized FP64 classical rollout (scripts/classical_optimized.cu): one cooperative launch per trajectory.
With network=hero_network(...), the same launch also evaluates the epoch-37 hero's learned correction on further
CTAs and adds it to the analytic M1 term (hero_optimized_rollout in the .cu file).

Same equations, FP64 precision, pad-1 interleaved M1-M6 recurrence, 2N Bernoulli grid, four GL2 iterations,
local integrating factors and spectral carry as the timed classical path, except that each iteration after the first
adds G_2 + ... + G_M (or the hero's correction) of the previous iteration's stages, so it runs behind the solver
(rollout_if_trial(..., carry_spectral=True, local_if=True, predict_hat=classical_hat(..., backend="interleaved_cufftdx",
pad_factor=1))). Batch one only. Saved-frame Gxi is evaluated afterwards exactly as rollout_if_trial does.

    uv run --no-sync python scripts/classical_optimized.py --build
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python scripts/classical_optimized.py --check --families stokes tanaka
"""
from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Any, cast
import ctypes
from functools import cache, partial
import os
from pathlib import Path
import shutil
import subprocess
import sys

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.solvers import time_integrator as ti  # noqa: E402

SOURCE = ROOT / "scripts/classical_optimized.cu"
LIBRARY = ROOT / "outputs/classical_optimized/classical_optimized.so"
HERO = "fourier_fused_features_product_overlap_exactg0_nestedfused_contextbatch_projectiontranspose_fieldstride_gelureuse_branchmajor_contextreal_cudacontext_cudahead_cudatail_cudaexactg1_cudafields"
MAXORDER, MAXPROD = 6, 8
SCHED_STRIDE = 3 + 2 * MAXPROD


def workspace_bytes(hero: bool) -> int:
    """Counters plus 256-byte aligned buffers, as workspace_layout in the .cu file."""
    sizes = [16 * 2 * 2 * 4096, 16 * 2 * 2048, 16 * 2 * 2 * 513]
    if hero:
        # R and bs alternate between two buffers. Each of 32 solver CTAs reads 14 ordinary pairs and 4 nested terms.
        sizes += [2 * 16 * 2 * 2 * 513, 4 * 2 * 28 * 1024, 4 * 2 * 8 * 1024, 4 * 2 * 8 * 1024,
                  4 * 2 * 28 * 1024, 8 * 2 * 32 * (14 + 4) * 32]
    else:  # R, the helpers' transpose buffer and their G_2 + ... + G_M
        sizes += [2 * 16 * 2 * 2 * 513, 16 * 2 * 2 * 4096, 16 * 2 * 2 * 513]
    return 256 + sum(-(-size // 256) * 256 for size in sizes)


def build(sm: int = 89, library: Path = LIBRARY, defines: tuple[str, ...] = ()) -> None:
    """An H100 (sm_90) build exchanges each stage's transposes through thread-block cluster shared memory."""
    library.parent.mkdir(parents=True, exist_ok=True)
    defines = (*defines, "-DDNO_CLUSTER") if sm == 90 else defines
    subprocess.run([shutil.which("nvcc") or "/usr/local/cuda-12.9/bin/nvcc", "-std=c++17", "-O3",
                    f"-arch=sm_{sm}", "--shared", "-Xcompiler", "-fPIC", f"-I{jax.ffi.include_dir()}", *defines,
                    str(SOURCE), "-o", str(library)], check=True)


@cache
def register() -> None:
    library = ctypes.CDLL(str(LIBRARY))
    for name in ("classical_optimized_rollout", "hero_optimized_rollout"):
        jax.ffi.register_ffi_target(name, jax.ffi.pycapsule(getattr(library, name)), platform="CUDA")


def pad_trunk(loaded: Any) -> Any:
    """The same model at the kernels' nearest trunk width, 128 or 160 channels (model width 256 or 320): zero-padded
    trunk weights give identical outputs, since every trunk layer is bias-free and GELU(0) = 0, so the padded channels
    stay zero."""
    channels = 128 if loaded.params["eta_feat_mix"]["kernel"].shape[0] <= 128 else 160
    pad = channels - loaded.params["eta_feat_mix"]["kernel"].shape[0]
    rows, columns, both = ((0, pad), (0, 0)), ((0, 0), (0, pad)), ((0, pad), (0, pad))
    widths = {"eta_feat_proj": columns, "eta_context_in": rows, "eta_context_expand": columns, "eta_feat_mix": both}
    params = {name: ({"kernel": jnp.pad(value["kernel"], widths[name])} if name in widths else
                     {**value, "phi_proj": {"kernel": jnp.pad(value["phi_proj"]["kernel"], rows)}}
                     if name.startswith("cs_block_") and "phi_proj" in value else value)
              for name, value in loaded.params.items()}
    return loaded._replace(model=loaded.model.clone(width=2 * channels), params=params)


def hero_network(loaded: Any, log_depth: jax.Array) -> tuple[jax.Array, ...]:
    """Depth-dependent filters and packed trunk weights of a width-256 or 320, 8x4-branch, 1-nested hero (batch one).

    Mirrors scripts/benchmark_dno_fusion.build_variant: FP32 wavenumbers, clipped log depth for the learned
    multipliers, TF32-exact FP16 mix/head fragments (pack_tail_weights) and the CUDA trunk's reciprocals.
    """
    from flax import linen as nn

    from scripts.benchmark_dno_dense import pack_tail_weights
    from dno_net_v2 import DepthAwareMultiplier, spline_filters

    model, params, nx = loaded.model, loaded.params, 1024
    k = (2 * jnp.pi / model.domain_length) * jnp.arange(nx // 2 + 1, dtype=jnp.float32)
    ops = jnp.stack((1j * k, -(k ** 2), jnp.sqrt(k), -1j * jnp.sign(k))).astype(jnp.complex64)
    log_h = jnp.minimum(log_depth.astype(jnp.float32).reshape(-1, 1), jnp.log(model.h_clip_max))
    ordinary = model.n_blocks - model.nested_blocks
    # The depth tables are computed once per case, so full-precision GEMMs cost nothing per step; XLA's default TF32
    # GEMMs put errors into the multipliers as large as the model's own Tanaka error (experiments-2026-12-04.md, 23:04).
    with jax.default_matmul_precision("highest"):
        if model.depth_tables:
            bank = spline_filters(params["depth_tables"], log_h, model.h_clip_max)[0].T
            filters, inner = jnp.split(bank, [model.n_blocks * model.latent], axis=0)
        else:
            multiplier = DepthAwareMultiplier(model.latent, model.domain_length, model.h_clip_max, model.mult_hidden,
                                              model.mult_layers, model.mult_residual, model.mult_scaled_inputs,
                                              model.mult_depth_film)

            def channels(name: str, start: int) -> jax.Array:
                return jnp.concatenate([
                    cast(jax.Array, multiplier.apply({"params": params[f"cs_block_{i}"][name]}, log_h, nx // 2 + 1))
                    for i in range(start, model.n_blocks)
                ], axis=-1)[0].T

            filters, inner = channels("m_shared", 0), channels("m_inner", ordinary)
        context_k, context_log_h = jnp.broadcast_arrays(k[None, :], log_h)
        conditioning = jnp.stack((jnp.log1p(context_k), context_log_h, jnp.tanh(jnp.exp(context_log_h) * context_k)),
                                 axis=-1)
        hidden = nn.tanh(conditioning @ params["eta_context_hidden"]["kernel"] + params["eta_context_hidden"]["bias"])
        context = 0.1 * nn.tanh(hidden @ params["eta_context_out"]["kernel"] + params["eta_context_out"]["bias"])
    # Depth-free weights concatenate on the host, so the function traces in log_depth (jit per depth).
    gamma = np.concatenate([params[f"cs_block_{i}"]["gamma"] for i in range(ordinary, model.n_blocks)])
    head = np.concatenate([params[f"cs_block_{i}"]["phi_proj"]["kernel"] for i in range(ordinary)], axis=-1)
    mix16, head16, (mix_scale, head_scale) = pack_tail_weights(params["eta_feat_mix"]["kernel"], head)
    scales = np.asarray(loaded.stats["feature_absmax"], dtype=np.float32)
    feature_scales = np.asarray(model.surface_feature_scales, dtype=np.float32)
    output_scale = float(loaded.stats["target_absmax"]) / model.target_scale
    consts = np.zeros(32, dtype=np.float32)
    consts[0] = 1 / (nx * float(scales[0]))
    consts[1] = model.xi_scale / (nx * float(scales[1]))
    consts[2:9] = np.float32(1) / feature_scales
    consts[9] = np.float32(1) / feature_scales[0]
    consts[10:14] = np.asarray(gamma)
    consts[14:17] = mix_scale, head_scale, output_scale / np.sqrt(model.n_blocks * model.latent)
    return (ops, filters.astype(jnp.float32), inner.astype(jnp.float32), context[0].astype(jnp.float32),
            params["eta_feat_proj"]["kernel"], params["eta_context_in"]["kernel"],
            params["eta_context_expand"]["kernel"], jnp.asarray(mix16), jnp.asarray(head16), jnp.asarray(consts))


def schedule(k: jax.Array, g0: jax.Array, order: int) -> tuple[np.ndarray, jax.Array]:
    """The interleaved recurrence's products and symbols, with physical slots E, X, Q0..Q_{M-1}, P2..P_M."""
    def q(j: int) -> int:
        return 2 + j

    def power(j: int) -> int:
        return 0 if j == 1 else order + j

    table = np.zeros(1 + MAXORDER * SCHED_STRIDE, dtype=np.int32)
    table[0] = order
    all_symbols = []
    for m in range(1, order + 1):
        products = [(power(m), 1)]
        if m % 2 == 0:
            r = m // 2
            symbols = [g0 * k ** (2 * (r - 1)) * (1j * k)]
            for s in range(r):
                products.extend(((power(2 * (r - s)), q(2 * s)), (power(2 * (r - s) - 1), q(2 * s + 1))))
                symbols.extend((k ** (2 * (r - s)), g0 * k ** (2 * (r - s - 1))))
        else:
            r = (m + 1) // 2
            symbols = [k ** (2 * (r - 1)) * (1j * k)]
            for s in range(r - 1):
                products.extend(((power(2 * (r - s) - 1), q(2 * s)), (power(2 * (r - s - 1)), q(2 * s + 1))))
                symbols.extend((g0 * k ** (2 * (r - s - 1)), k ** (2 * (r - s - 1))))
            products.append((power(1), q(2 * (r - 1))))
            symbols.append(g0)
        if m < order:
            products.append((0, power(m)))
        row = 1 + (m - 1) * SCHED_STRIDE
        table[row:row + 3] = (len(products), len(symbols), len(all_symbols))
        table[row + 3:row + 3 + 2 * len(products)] = np.asarray(products, dtype=np.int32).ravel()
        all_symbols.extend(jnp.broadcast_to(symbol, k.shape).astype(jnp.complex128) for symbol in symbols)
    return table, jnp.stack(all_symbols)


def optimized_rollout(initial: ti.State, times: jax.Array, *, params: ti.SolverParams, substeps: int,
                       predict_hat: Callable[[jax.Array, jax.Array], jax.Array],
                       network: tuple[jax.Array, ...] | None = None, nnet: int = 64,
                       save_every_step: bool = False) -> dict[str, jax.Array]:
    """Batch-one rollout; predict_hat evaluates the saved-frame Gxi like rollout_if_trial.

    With network, the RHS is the hero's: analytic M1 (G0 + G1) plus the learned correction on nnet CTAs.
    """
    if params.nx != 1024 or params.pad_factor != 1 or params.nonlinear_ramp_time is not None or initial.eta.shape[0] != 1:
        raise ValueError("optimized rollout supports batch one [1, 1024], pad 1 and no nonlinear ramp")
    register()
    nx = params.nx
    initial = ti.project_zero_mean_xi(initial)
    full = ti.myfft(jnp.stack(initial)[:, 0], nx)
    reflected = jnp.concatenate((full[..., :1], full[..., :0:-1]), axis=-1)
    raw = full[..., :nx // 2 + 1]
    sym = (0.5 * (full + jnp.conj(reflected)))[..., :nx // 2 + 1]
    k = params.k[:nx // 2 + 1]
    g0 = jnp.reshape(params.g0, (-1, nx))[0, :nx // 2 + 1]
    root3 = jnp.sqrt(jnp.asarray(3.0, dtype=jnp.float64))
    c = jnp.array([0.5 - root3 / 6, 0.5 + root3 / 6])
    weights = jnp.array([0.25, 0.25 - root3 / 6, 0.25 + root3 / 6, 0.25])
    dt = (times[1:] - times[:-1]) / substeps
    tau = dt[:, None] * jnp.concatenate((c, jnp.ones(1)))
    omega = jnp.sqrt(params.gravity * g0)
    cosine = jnp.cos(omega * tau[..., None])
    sine = jnp.where(omega > 0, jnp.sin(omega * tau[..., None]) / omega, 0.0)
    if save_every_step:
        # Change only the output cadence: use the original interval's rounded dt and rotations at every step.
        inner_times = times[:-1, None] + dt[:, None] * jnp.arange(1, substeps)
        times = jnp.concatenate((times[:1], jnp.column_stack((inner_times, times[1:])).ravel()))
        cosine, sine, dt = (jnp.repeat(a, substeps, axis=0) for a in (cosine, sine, dt))
        substeps = 1
    mask = (jnp.abs(k) <= params.filter_fraction * jnp.max(jnp.abs(params.k))).astype(jnp.float64)
    table, symbols = schedule(k, g0, 1 if network else params.dno_order)
    outputs = (jax.ShapeDtypeStruct((dt.shape[0], 2, nx // 2 + 1), jnp.complex128),
               jax.ShapeDtypeStruct((workspace_bytes(network is not None),), jnp.uint8))
    solver = (raw, sym, cosine, sine, dt, g0, k, mask, symbols, jnp.asarray(table), weights)
    frames, _ = (jax.ffi.ffi_call("hero_optimized_rollout", outputs)(
        *solver, *network, substeps=np.int64(substeps), nnet=np.int64(nnet)) if network else
        jax.ffi.ffi_call("classical_optimized_rollout", outputs)(*solver, substeps=np.int64(substeps)))
    fields = jnp.fft.irfft(frames, n=nx)[:, :, None]
    eta = jnp.concatenate((initial.eta[None], fields[:, 0]))
    xi = jnp.concatenate((initial.xi[None], fields[:, 1]))
    spectra = jnp.fft.rfft(jnp.stack((eta, xi), axis=-2), axis=-1).at[..., nx // 2].set(0)
    # One saved frame per call: the hero's custom inference kernels take batch-one inputs.
    gxi = jnp.fft.irfft(jax.lax.map(lambda frame: predict_hat(frame[..., 0, :], frame[..., 1, :]), spectra), n=nx)
    if params.filter_fraction < 1.0:
        gxi = ti.apply_lowpass(gxi, params.k, params.filter_fraction)
    return {"times": times, "eta": eta, "xi": xi, "gxi": gxi}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--check", action="store_true", help="Compare with rollout_if_trial on saved first cases.")
    parser.add_argument("--families", nargs="+", default=["stokes"])
    parser.add_argument("--orders", nargs="+", type=int, default=[1, 2, 3, 4, 5, 6])
    parser.add_argument("--steps", type=int, default=0, help="0 uses the full saved trajectory.")
    parser.add_argument("--hero", action="store_true", help="Check the hero against its optimized graph path.")
    parser.add_argument("--nnet", type=int, default=64)
    args = parser.parse_args()
    if args.build:
        build()
    if args.check:
        from scripts.benchmark_classical import classical_hat
        from scripts.benchmark_surrogate_rhs import rollout_if_trial
        from solver.evals.eval_suite import FAMILY_CONFIGS

        jax.config.update("jax_enable_x64", True)
        for family in args.families:
            cfg = FAMILY_CONFIGS[family]
            source = next((ROOT / "outputs/c27_tanaka_hard128_full_equal_local_20260918").glob(
                f"eval_best_current_test_stratified_n32*/{family}_trajs.npz"))
            with np.load(source) as saved:
                frames = args.steps // cfg.substeps + 1 if args.steps else len(saved["times"])
                times = jnp.asarray(saved["times"][:frames])
                initial = ti.State(jnp.asarray(saved["truth_eta"][0, :1]), jnp.asarray(saved["truth_xi"][0, :1]))
                depth = jnp.asarray(saved["depths"][:1])
            if args.hero:
                from unittest.mock import patch

                from scripts.benchmark_dno_fusion import build_variant
                from scripts.benchmark_surrogate_rhs import physical_from_spectral, rhs_nonlinear_if_spectral
                from solver.evals.model_rollout import load_run

                run = ROOT / "outputs/c27_nested_b16_ema_low_lr_ep60_20261014"
                loaded = load_run(run, checkpoint="best_weight_ema", checkpoint_dir=run / "rollout_best_epoch37_ckpt")
                params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=1, pad_factor=1,
                                               filter_fraction=cfg.filter_fraction)
                predict = build_variant(loaded, jnp.log(depth), 1024, HERO, fft_ept=8,
                                        solver_g0=params.g0[..., :513])
                with patch("solver.evals.model_rollout._rhs_nonlinear_if_surrogate", partial(
                        rhs_nonlinear_if_spectral, pack_ffts="all", predict_correction=None, predict_hat=predict)):
                    reference = jax.jit(partial(
                        rollout_if_trial, params=params, substeps=cfg.substeps, carry_spectral=True, local_if=True,
                        predict_gxi=partial(physical_from_spectral, predict_hat=predict), predict_hat=predict,
                        unroll_stages=True, bernoulli_fft="cufftdx_both", materialize_spectra=True))(initial, times)
                candidate = jax.jit(partial(optimized_rollout, params=params, substeps=cfg.substeps,
                                            predict_hat=predict, network=hero_network(loaded, jnp.log(depth)),
                                            nnet=args.nnet))(initial, times)
                differences = {}
                for key in ("eta", "xi", "gxi"):
                    a, b = np.asarray(candidate[key]), np.asarray(reference[key])
                    differences[key] = (np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1).clip(1e-300))[:, 0]
                for frame in sorted({1, 2, 5, frames // 4, frames - 1}):
                    print(f"{family} hero frame {frame}: relative eta/xi/gxi {differences['eta'][frame]:.3e}/"
                          f"{differences['xi'][frame]:.3e}/{differences['gxi'][frame]:.3e}", flush=True)
                continue
            for order in args.orders:
                params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=order, pad_factor=1,
                                               filter_fraction=cfg.filter_fraction)
                predict = partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024, order=order,
                                  pad_factor=1, backend="interleaved_cufftdx", precision="fp64", ept=8)
                reference = jax.jit(partial(rollout_if_trial, params=params, substeps=cfg.substeps,
                                            carry_spectral=True, local_if=True, predict_hat=predict,
                                            unroll_stages=True, bernoulli_fft="cufftdx_both",
                                            materialize_spectra=True))(initial, times)
                candidate = jax.jit(partial(optimized_rollout, params=params, substeps=cfg.substeps,
                                            predict_hat=predict))(initial, times)
                differences = {}
                for key in ("eta", "xi", "gxi"):
                    a, b = np.asarray(candidate[key]), np.asarray(reference[key])
                    differences[key] = float((np.linalg.norm(a - b, axis=-1)
                                              / np.linalg.norm(b, axis=-1).clip(1e-300)).max())
                print(f"{family} M{order} frames {frames}: max relative eta/xi/gxi "
                      f"{differences['eta']:.3e}/{differences['xi']:.3e}/{differences['gxi']:.3e}", flush=True)
