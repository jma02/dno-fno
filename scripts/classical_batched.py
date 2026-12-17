"""Throughput FP64 classical rollout (scripts/classical_batched.cu): one CTA per simulation, B simulations per launch.

The scheme of rollout_if_trial(..., carry_spectral=True, local_if=True, predict_hat=classical_hat(...,
backend="interleaved", pad_factor=1, precision="fp64")): GL2 with four fixed-point iterations that each evaluate the
full RHS, local integrating factors, the interleaved M1..M6 recurrence and the 2N Bernoulli grid.
Use pad_factor=2 for dealiased DNO products. nx = 1024 only.
For the unpadded M1--M5 comparison, lagged=True uses the single-wave solver's stage schedule.

    uv run --no-sync python scripts/classical_batched.py --build
    uv run --no-sync python scripts/classical_batched.py --build --pad-factor 2
    uv run --no-sync python scripts/classical_batched.py --check-lagged
    CUDA_VISIBLE_DEVICES=1 uv run --no-sync python scripts/classical_batched.py --reference --dataset --time
"""
from __future__ import annotations

import argparse
import ctypes
from functools import cache, partial
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scripts.classical_optimized import SCHED_STRIDE, schedule  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402

SOURCE = ROOT / "scripts/classical_batched.cu"
LIBRARIES = {1: ROOT / "outputs/classical_batched/classical_batched.so",
             2: ROOT / "outputs/classical_batched/classical_batched_pad2.so"}
NX, HALF = 1024, 512
TANAKA = ROOT / "outputs/twoway_dataset_20261120/timing_tanaka/batches/tanaka/batch_000000.npz"


def build(pad_factor: int = 1) -> None:
    library = LIBRARIES[pad_factor]
    library.parent.mkdir(parents=True, exist_ok=True)
    # Build beside the library and rename over it, so running processes keep the version they loaded.
    staged = library.with_suffix(".so.new")
    subprocess.run([shutil.which("nvcc") or "/usr/local/cuda-12.9/bin/nvcc", "-std=c++17", "-O3", "-arch=sm_89",
                    f"-DDNO_PAD_FACTOR={pad_factor}",
                    "--shared", "-Xcompiler", "-fPIC", f"-I{jax.ffi.include_dir()}", str(SOURCE), "-o", str(staged)],
                   check=True)
    staged.replace(library)


@cache
def register(pad_factor: int, lagged: bool) -> str:
    path = LIBRARIES[pad_factor]
    library = ctypes.CDLL(str(path))
    target = f"{path.stem}_lagged_rollout" if lagged else f"{path.stem}_rollout"
    handler = library.classical_batched_lagged_rollout if lagged else library.classical_batched_rollout
    jax.ffi.register_ffi_target(target, jax.ffi.pycapsule(handler), platform="CUDA")
    return target


def batched_rollout(eta0: jax.Array, xi0: jax.Array, depth: jax.Array, times: jax.Array, *, substeps: int,
                    order: int, filter_fraction: float, ramp_time: jax.Array | None = None,
                    ramp_order: int = 4, pad_factor: int = 1, lagged: bool = False) -> tuple[jax.Array, jax.Array]:
    """eta, xi [len(times), B, 1024] from eta0, xi0 [B, 1024] and depth [B]; requires jax_enable_x64.

    ramp_time [B] multiplies the nonlinear RHS by 1 - exp(-(t / ramp_time)^ramp_order) (Dommermuth start-up).
    """
    if lagged and (pad_factor != 1 or not 1 <= order <= 5):
        raise ValueError("Lagged evaluation requires unpadded M1–M5")
    target = register(pad_factor, lagged)
    params = ti.make_solver_params(NX, 2 * np.pi, depth[:, None], dno_order=order, pad_factor=pad_factor,
                                   filter_fraction=filter_fraction)
    k, g0 = params.k[:HALF + 1], params.g0[:, :HALF + 1]
    initial = ti.project_zero_mean_xi(ti.State(eta0, xi0))
    spectra = jnp.fft.rfft(jnp.stack(initial, axis=1))[..., :HALF]
    table, _ = schedule(k, g0[0], order)
    symbols = jax.vmap(lambda g: schedule(k, g, order)[1])(g0)[..., :HALF]
    # Each order's first symbol carries the factor i k; the scale undoes the packed split and the N^2 of products.
    imaginary = np.zeros(symbols.shape[1], dtype=bool)
    imaginary[table[1 + SCHED_STRIDE * np.arange(order) + 2]] = True
    sigma = jnp.where(imaginary[:, None], symbols.imag, symbols.real) * (-0.5 / NX ** 2)
    root3 = jnp.sqrt(jnp.asarray(3.0, dtype=jnp.float64))
    consts = jnp.stack((0.5 - root3 / 6, 0.5 + root3 / 6, jnp.asarray(0.25), 0.25 - root3 / 6, 0.25 + root3 / 6,
                        jnp.asarray(0.25)))
    # Correctly rounded twiddles: float64 exp(2 pi i m / N) is off by up to 7e-16, which the high orders amplify.
    angle = np.longdouble("3.14159265358979323846264338327950288") * np.arange(2 * NX, dtype=np.longdouble) / NX
    turn = np.cos(angle).astype(np.float64) + 1j * np.sin(angle).astype(np.float64)
    tw, shift = np.conj(turn[0:2 * NX:2]), turn[:HALF]
    mask = (jnp.abs(params.k[:HALF]) <= filter_fraction * jnp.max(jnp.abs(params.k))).astype(jnp.float64)
    frames = jax.ShapeDtypeStruct((times.shape[0], eta0.shape[0], NX), jnp.float64)
    slots = (2 * 6 + 1) * pad_factor + 5
    work = 2 * slots * NX + 2 * (2 + 4 + 4 + 4) * HALF + 3 * 2 * HALF  # doubles per simulation, as WORK in the .cu
    eta, xi, _ = jax.ffi.ffi_call(target, (
        frames, frames, jax.ShapeDtypeStruct((eta0.shape[0] * work * 8,), jnp.uint8)))(
        initial.eta, initial.xi, spectra, g0[:, :HALF], sigma, (times[1:] - times[:-1]) / substeps, times[:-1],
        jnp.zeros(eta0.shape[0]) if ramp_time is None else jnp.asarray(ramp_time, jnp.float64), jnp.asarray(tw),
        jnp.asarray(shift), params.k[:HALF], mask, consts, jnp.asarray(table), substeps=np.int64(substeps),
        ramp_order=np.int64(ramp_order))
    return eta, xi


def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--pad-factor", type=int, choices=LIBRARIES, default=1)
    parser.add_argument("--check-lagged", action="store_true", help="Compare M1–M5 with the single-wave CUDA solver.")
    parser.add_argument("--reference", action="store_true",
                        help="Compare with rollout_if_trial in FP64 (Tanaka M6 and Benjamin-Feir M4).")
    parser.add_argument("--cases", type=int, default=4)
    parser.add_argument("--dataset", action="store_true", help="Compare with the 128 saved Tanaka simulations.")
    parser.add_argument("--time", action="store_true", help="Seconds per T = 200 simulation, with optimized_rollout.")
    parser.add_argument("--batches", nargs="+", type=int, default=[128, 256, 512])
    args = parser.parse_args()
    if args.build:
        build(args.pad_factor)
    if args.check_lagged:
        from scripts.benchmark_classical import classical_hat
        from scripts.classical_lagged import lagged_rollout
        from scripts.classical_optimized import optimized_rollout

        jax.config.update("jax_enable_x64", True)
        x = 2 * jnp.pi * jnp.arange(NX) / NX
        depth = jnp.array([0.04, 1.0])
        eta0 = jnp.stack((0.004 * jnp.cos(23 * x), 0.003 * jnp.sin(31 * x))) + 0.001 * jnp.sin(19 * x)
        xi0 = jnp.stack((0.001 * jnp.sin(23 * x), -0.0006 * jnp.cos(31 * x)))
        times = jnp.arange(5) * 0.2
        for order in range(1, 6):
            actual = batched_rollout(eta0, xi0, depth, times, substeps=20, order=order,
                                     filter_fraction=0.25, lagged=True)
            portable = lagged_rollout(eta0, xi0, depth, times, substeps=20, order=order)
            for name, field, baseline in zip(("eta", "xi"), portable, actual, strict=True):
                error = relative(np.asarray(field), np.asarray(baseline))
                np.testing.assert_array_less(error, 1e-11, err_msg=f"Portable M{order} {name}")
            for i in range(len(depth)):
                params = ti.make_solver_params(NX, 2 * np.pi, depth[i:i + 1, None], dno_order=order,
                                               pad_factor=1, filter_fraction=0.25)
                predict = partial(classical_hat, k=params.k[:HALF + 1], g0=params.g0[:, :HALF + 1], nx=NX,
                                  order=order, pad_factor=1, backend="interleaved", precision="fp64")
                expected = optimized_rollout(ti.State(eta0[i:i + 1], xi0[i:i + 1]), times, params=params,
                                             substeps=20, predict_hat=predict)
                for name, field in zip(("eta", "xi"), actual, strict=True):
                    error = relative(np.asarray(field[:, i]), np.asarray(expected[name][:, 0]))
                    np.testing.assert_array_less(error, 1e-11, err_msg=f"M{order} wave {i} {name}")
            print(f"M{order} lagged eta and xi passed", flush=True)
    if not (args.reference or args.dataset or args.time):
        sys.exit(0)
    jax.config.update("jax_enable_x64", True)
    band = np.abs(np.fft.rfftfreq(NX, 1 / NX)) <= 128
    with np.load(TANAKA) as saved:
        local, saved_t = saved["simulation_local_index"], saved["time"]
        saved_eta, saved_xi, saved_depth = saved["eta"], saved["xi"], saved["depth"]
    starts = np.flatnonzero(saved_t == 0)[np.argsort(local[saved_t == 0])]
    tanaka = tuple(jnp.asarray(array[starts], jnp.float64) for array in (saved_eta, saved_xi, saved_depth))
    if args.reference:
        from scripts.benchmark_classical import classical_hat
        from scripts.benchmark_surrogate_rhs import rollout_if_trial

        source = next((ROOT / "outputs/c27_tanaka_hard128_full_equal_local_20260918").glob(
            "eval_best_current_test_stratified_n32*/benjamin_feir_trajs.npz"))
        with np.load(source) as saved:
            bf = (jnp.asarray(saved["truth_eta"][0]), jnp.asarray(saved["truth_xi"][0]), jnp.asarray(saved["depths"]))
        for name, (eta0, xi0, depth), order, fraction, ramp in (
                ("tanaka", tanaka, 6, 0.25, None), ("benjamin_feir", bf, 4, 0.5, None),
                ("tanaka ramped", tanaka, 6, 0.25, 20.0 + 10.0 * np.arange(args.cases))):
            eta0, xi0, depth = (array[:args.cases] for array in (eta0, xi0, depth))
            times = jnp.arange(2501) * 0.08
            params = ti.make_solver_params(NX, 2 * np.pi, depth[:, None], dno_order=order, pad_factor=args.pad_factor,
                                           filter_fraction=fraction)
            if ramp is not None:
                params = params._replace(nonlinear_ramp_time=jnp.asarray(ramp))
            predict = partial(classical_hat, k=params.k[:HALF + 1], g0=params.g0[:, :HALF + 1], nx=NX, order=order,
                              pad_factor=args.pad_factor, backend="interleaved", precision="fp64")
            started = time.perf_counter()
            reference = jax.jit(partial(rollout_if_trial, params=params, substeps=8, carry_spectral=True,
                                        local_if=True, predict_hat=predict))(ti.State(eta0, xi0), times)
            reference = {key: np.asarray(reference[key]) for key in ("eta", "xi")}
            reference_s = time.perf_counter() - started
            started = time.perf_counter()
            eta, xi = jax.jit(partial(batched_rollout, substeps=8, order=order, filter_fraction=fraction,
                                      pad_factor=args.pad_factor))(
                eta0, xi0, depth, times, ramp_time=None if ramp is None else jnp.asarray(ramp))
            eta, xi = np.asarray(eta), np.asarray(xi)
            batched_s = time.perf_counter() - started
            for key, value in (("eta", eta), ("xi", xi)):
                error = relative(value, reference[key])
                print(f"{name} M{order} K{int(fraction * HALF)}, {args.cases} sims, T=200: max relative {key} "
                      f"{error.max():.3e} (t=8: {error[100].max():.3e}, t=80: {error[1000].max():.3e})", flush=True)
            print(f"  rollout_if_trial {reference_s:.1f} s, batched {batched_s:.1f} s (both incl. compile)", flush=True)
    if args.dataset:
        run = jax.jit(partial(batched_rollout, times=jnp.arange(2501) * 0.08, substeps=8, order=6,
                              filter_fraction=0.25, pad_factor=args.pad_factor))
        errors = {"eta": [], "xi": []}
        for chunk in range(0, len(starts), 64):
            eta, xi = (np.asarray(field) for field in run(*(array[chunk:chunk + 64] for array in tanaka)))
            for sim in range(chunk, min(chunk + 64, len(starts))):
                rows = np.flatnonzero(local == sim)
                frames = np.round(saved_t[rows] / 0.08).astype(int)
                for key, value, stored in (("eta", eta, saved_eta), ("xi", xi, saved_xi)):
                    projected = np.fft.irfft(np.fft.rfft(value[frames, sim - chunk]) * band, n=NX)
                    errors[key].append(relative(projected, stored[rows].astype(np.float64)).max())
        for key, values in errors.items():
            print(f"dataset {len(values)} sims: per-sim max relative {key} over stored frames: "
                  f"median {np.median(values):.2e}, max {np.max(values):.2e}", flush=True)
    if args.time:
        from scripts.benchmark_classical import classical_hat
        from scripts.classical_optimized import optimized_rollout

        times = jnp.arange(251) * 0.8  # T = 200 at dt = 0.01 with 80 substeps per saved frame

        def existing(eta0: jax.Array, xi0: jax.Array, depth: jax.Array) -> jax.Array:
            params = ti.make_solver_params(NX, 2 * np.pi, depth[:, None], dno_order=6, pad_factor=1,
                                           filter_fraction=0.25)
            predict = partial(classical_hat, k=params.k[:HALF + 1], g0=params.g0[..., :HALF + 1], nx=NX, order=6,
                              pad_factor=1, backend="interleaved", precision="fp64")
            return optimized_rollout(ti.State(eta0, xi0), times, params=params, substeps=80, predict_hat=predict)["eta"]

        existing_run = jax.jit(existing).lower(*(array[:1] for array in tanaka)).compile()
        for batch in args.batches:
            inputs = tuple(jnp.resize(array, (batch, *array.shape[1:])) for array in tanaka)
            run = jax.jit(partial(batched_rollout, times=times, substeps=80, order=6, filter_fraction=0.25,
                                  pad_factor=args.pad_factor)).lower(
                *inputs).compile()
            started = time.perf_counter()
            jax.block_until_ready(run(*inputs))
            batched_s = time.perf_counter() - started
            started = time.perf_counter()
            for sim in range(2):
                jax.block_until_ready(existing_run(*(array[sim:sim + 1] for array in inputs)))
            existing_s = (time.perf_counter() - started) / 2
            print(f"B={batch}: batched {batched_s:.1f} s = {batched_s / batch:.3f} s/sim; "
                  f"optimized_rollout {existing_s:.2f} s/sim (two sims right after)", flush=True)
