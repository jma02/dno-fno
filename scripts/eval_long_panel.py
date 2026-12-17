"""Extend an s004 test panel to T=1000 with the projected FB384 EMA and FP64 M6.

Run the model stage on an Ada GPU after scoring the same EMA at T=200.
Use --n-ics 1024 for the expanded panel. Each trajectory starts at t=0 and must reproduce its saved errors
through T=200. The score stage reuses the shared M6 archive. If it is missing, run
check and then reference to extend M6 from the saved T=200 states.
Use --reference-pad 2 for check, reference and score to keep the faster continuations
and their scores separate. Saved Neumann data always use 8x padding.
On Ada, build scripts/classical_batched.py --build --pad-factor 2 and add
--cuda-batched to check and reference for the dealiased FP64 kernel.
For an unpadded classical comparison, build scripts/classical_batched.py --build
and pass --order 1 through --order 5 to model and score. Each order has its own
output directory and reuses the shared M6 reference.
The score stage also reads the six FP64 frames and full validity history
produced by scripts.classical_lagged on ROCm.
With JAX_PLATFORMS=cpu, run one process per socket on disjoint families.
For remote M6 workers, use pack to save the last two reference frames, then run
check and reference with --restart-dir and disjoint half-open --cases ranges.
"""
import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.eval_suite import FAMILY_CONFIGS, TRUTH_DRIFT_TOL  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

jax.config.update("jax_enable_x64", True)
RUN = ROOT / "outputs/fb384_projected/epoch10/activation_precision"
TIMES = np.arange(1251, dtype=np.float64) * 0.8
RESTART = 250
MODEL_BLOCK = 32
TAIL_BLOCK = 16
FIELDS = ("eta", "xi", "gxi")


def rel_l2(actual: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.linalg.norm(actual - reference, axis=-1) / np.linalg.norm(reference, axis=-1)


def snapshot(path: Path, *, keep_existing: bool = False, **arrays: np.ndarray) -> None:
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        np.savez(temp, allow_pickle=False, **arrays)
        if keep_existing:
            with suppress(FileExistsError):
                os.link(temp, path)
        else:
            temp.replace(path)


def cuda_history(solve: Callable[[ti.State, jax.Array, jax.Array], dict[str, jax.Array]],
                 initial: dict[str, np.ndarray], depths: np.ndarray, times: np.ndarray,
                 label: str) -> dict[str, np.ndarray]:
    """Limit each launch to 800 steps and keep the original frame at chunk boundaries."""
    tic = time.monotonic()
    result = {s: np.empty((len(times), *frame.shape), dtype=frame.dtype) for s, frame in initial.items()}
    for s, frame in initial.items():
        result[s][0] = frame
    depth = jnp.asarray(depths)
    for offset in range(0, len(times) - 1, 10):
        state = ti.State(result["eta"][offset], result["xi"][offset])
        grid = jnp.asarray(times[offset:offset + 11])
        chunk = jax.device_get(solve(state, depth, grid))
        for s in result:
            result[s][offset + 1:offset + 11] = chunk[s][1:]
        if (offset + 10) % 100 == 0:
            print(f"{label} t={times[offset+10]:g} after {time.monotonic()-tic:.1f}s", flush=True)
    return result


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=("pack", "check", "model", "reference", "score"))
parser.add_argument("--restart-dir", type=Path, help="Compact M6 restarts written by pack or read by check/reference")
parser.add_argument("--cases", type=int, nargs=2, metavar=("START", "STOP"), help="M6 case range, excluding STOP")
parser.add_argument("--n-ics", type=int, choices=(32, 1024), default=32)
parser.add_argument("--order", type=int, choices=range(1, 6), help="Evaluate a batched classical order in model/score")
parser.add_argument("--reference-pad", type=int, choices=(2, 8), default=8)
parser.add_argument("--cuda-batched", action="store_true", help="Run 2x M6 with the batched Ada kernel")
parser.add_argument("--families", nargs="+", default=["stokes", "tanaka", "benjamin_feir", "jonswap_tma"],
                    choices=FAMILY_CONFIGS)
args = parser.parse_args()
if args.order and args.stage not in ("model", "score"):
    parser.error("--order requires model or score")
if args.cuda_batched and (args.stage not in ("check", "reference") or args.reference_pad != 2):
    parser.error("--cuda-batched requires check/reference with --reference-pad 2")
if args.cuda_batched or (args.order and args.stage == "model"):
    if jax.default_backend() != "gpu":
        parser.error("Batched rollouts require an NVIDIA GPU")

if args.stage == "pack" and not args.restart_dir:
    parser.error("pack requires --restart-dir")
if args.restart_dir and args.stage not in ("pack", "check", "reference"):
    parser.error("compact restarts are only for M6 generation")
first, stop = args.cases or (0, args.n_ics)
if args.cases and (args.stage not in ("check", "reference") or not 0 <= first < stop <= args.n_ics
                   or first % TAIL_BLOCK or stop % TAIL_BLOCK):
    parser.error("--cases requires check/reference and an in-range interval aligned to 16 cases")
SHORT = ROOT / f"outputs/test_panel_s004_{args.n_ics}_T200"
OUT = RUN / f"test_panel_s004_{args.n_ics}_T1000"
suffix = "_pad2" if args.reference_pad == 2 else ""
REFERENCE = ROOT / "outputs" / OUT.name / f"reference{suffix}"
if args.order:
    OUT = OUT / f"M{args.order}"
SCORES = OUT / f"scores{suffix}"
for folder in (OUT / "model", REFERENCE, SCORES):
    folder.mkdir(parents=True, exist_ok=True)

if args.stage == "model" and not args.order:
    from scripts.classical_optimized import pad_trunk
    from solver.evals.model_rollout import load_run

    hero = pad_trunk(load_run(RUN, checkpoint="weight_ema"))
    print(f"Scoring {RUN} EMA epoch {hero.epoch}", flush=True)

for family in args.families:
    cfg = FAMILY_CONFIGS[family]
    compact = args.restart_dir and args.stage != "pack"
    source = args.restart_dir / f"{family}_restart.npz" if compact else SHORT / f"{family}_trajs.npz"
    with np.load(source) as archive:
        fields = ("eta", "xi") if args.stage == "model" else FIELDS
        short = {k: archive[k] for k in ("times", "depths", "simulation_ids")}
        for field in fields:
            key = f"truth_{field}"
            short[key] = archive[key][-2:].copy() if args.stage in ("pack", "check", "reference") else archive[key]
    t, h, ids = short["times"], short["depths"], short["simulation_ids"]
    np.testing.assert_array_equal(t, TIMES[RESTART-1:RESTART+1] if compact else TIMES[:RESTART+1])
    np.testing.assert_equal(len(ids), args.n_ics)
    if args.stage == "pack":
        args.restart_dir.mkdir(parents=True, exist_ok=True)
        short["times"] = t[-2:]
        snapshot(args.restart_dir / f"{family}_restart.npz", **short)
        continue
    model_paths = {i: OUT / "model" / (f"{family}_trajs.npz" if len(ids) == MODEL_BLOCK else f"{family}_{i:04d}.npz")
                   for i in range(0, len(ids), MODEL_BLOCK)}

    if args.stage == "model" and args.order:
        from scripts.classical_batched import batched_rollout

        @jax.jit
        def classical(state: ti.State, depth: jax.Array, times: jax.Array) -> dict[str, jax.Array]:
            a, b = batched_rollout(state.eta, state.xi, depth, times, substeps=cfg.substeps,
                                   order=args.order, filter_fraction=cfg.filter_fraction, lagged=True)
            return {"eta": a, "xi": b}

        with np.load(RUN / SHORT.name / f"{family}_histories.npz") as cache:
            previous = cache[f"{family}_{args.order}"]
        pending = [start for start, path in model_paths.items() if not path.exists()]
        blocks = 256 // MODEL_BLOCK
        for i in range(0, len(pending), blocks):
            starts = pending[i:i + blocks]
            sl = np.concatenate([np.arange(j, j + MODEL_BLOCK) for j in starts])
            label = f"{family} M{args.order} batch starting at {starts[0]}"
            initial = {s: short[f"truth_{s}"][0, sl] for s in ("eta", "xi")}
            result = cuda_history(classical, initial, h[sl], TIMES, label)
            # The batched FFT has different roundoff from the single-trajectory FFT.
            with np.errstate(all="ignore"):
                error = rel_l2(result["eta"][:len(t)], short["truth_eta"][:, sl])
                gap = np.abs(error - previous[:, sl])
            changed = np.count_nonzero(np.isfinite(error) != np.isfinite(previous[:, sl]))
            print(f"{label} T=200 prefix max error difference {np.nanmax(gap):.3g}, "
                  f"finite-status differences {changed}", flush=True)
            for j, start in enumerate(starts):
                cols = slice(j * MODEL_BLOCK, (j + 1) * MODEL_BLOCK)
                snapshot(model_paths[start], times=TIMES, depths=h[sl[cols]], simulation_ids=ids[sl[cols]],
                         eta=result["eta"][:, cols], xi=result["xi"][:, cols])
        continue

    if args.stage == "model":
        from scripts.benchmark_classical import classical_hat
        from scripts.classical_optimized import hero_network, optimized_rollout

        @jax.jit
        def predict(state: ti.State, depth: jax.Array) -> tuple[jax.Array, jax.Array]:
            params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=1,
                                           pad_factor=1, filter_fraction=cfg.filter_fraction)
            saved = partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024,
                            order=1, pad_factor=1, backend="interleaved_cufftdx", precision="fp64")
            fields = optimized_rollout(state, jnp.asarray(TIMES), params=params, substeps=cfg.substeps,
                                       predict_hat=saved, network=hero_network(hero, jnp.log(depth)), nnet=64)
            return fields["eta"][:, 0], fields["xi"][:, 0]

        with np.load(RUN / SHORT.name / f"{family}_histories.npz") as cache:
            previous = cache[f"{family}_ema"]
        for start, model_path in model_paths.items():
            if model_path.exists():
                continue
            sl = slice(start, start + MODEL_BLOCK)
            eta, xi = [], []
            for i in range(start, start + MODEL_BLOCK):
                tic = time.monotonic()
                state = ti.State(*(jnp.asarray(short[f"truth_{s}"][0, i:i+1]) for s in ("eta", "xi")))
                e, x = map(np.asarray, predict(state, jnp.asarray(h[i:i+1])))
                np.testing.assert_array_equal(rel_l2(e[:len(t)], short["truth_eta"][:, i]), previous[:, i])
                eta.append(e)
                xi.append(x)
                ok = np.isfinite(e).all() and np.isfinite(x).all() and (e + h[i] > 0).all()
                print(f"{family} model {i+1}/{len(ids)} id={ids[i]}: T=200 prefix exact, "
                      f"T=1000 finite and positive depth={ok}, {time.monotonic()-tic:.1f}s", flush=True)
            snapshot(model_path, times=TIMES, depths=h[sl], simulation_ids=ids[sl],
                     eta=np.stack(eta, axis=1), xi=np.stack(xi, axis=1))

    if args.stage in ("check", "reference"):
        cpu = jax.default_backend() == "cpu"
        batch = 256 if args.reference_pad == 2 else 128
        if cpu:
            batch = 32
        elif args.n_ics == 32:
            batch = TAIL_BLOCK

        @jax.jit
        def reference(state: ti.State, depth: jax.Array, times: jax.Array) -> dict[str, jax.Array]:
            # Each binary product has bandwidth at most 2*511 before the next
            # projection. A 2048-point FFT resolves it without aliasing.
            params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=6,
                                           pad_factor=args.reference_pad, filter_fraction=cfg.filter_fraction)
            if args.cuda_batched:
                from scripts.classical_batched import batched_rollout

                a, b = batched_rollout(state.eta, state.xi, depth, times, substeps=cfg.substeps, order=6,
                                       filter_fraction=cfg.filter_fraction, pad_factor=2)
                fields = {"eta": a, "xi": b}
            else:
                fields = ti.rollout(state, times, params, save_gxi=False, substeps_per_interval=cfg.substeps,
                                    method="gl2_if", implicit_iterations=4, zero_mean_xi=True)
            # Evaluate saved-frame Gxi one frame at a time: padding all 1001 frames together exhausts VRAM.
            def gxi(frame: tuple[jax.Array, jax.Array]) -> jax.Array:
                value = dno_series_eval(*frame, params.k, params.depth, 6, pad_factor=8)
                return ti.apply_lowpass(value, params.k, cfg.filter_fraction)

            return {**fields, "gxi": jax.lax.map(gxi, (fields["eta"], fields["xi"]))}

        for i in range(first, stop, batch):
            end = min(i + batch, stop)
            paths = {j: REFERENCE / f"{family}_tail_{j:02d}.npz" for j in range(i, end, TAIL_BLOCK)}
            if args.stage == "reference":
                paths = {j: path for j, path in paths.items() if not path.exists()}
            if paths:
                sl = np.concatenate([np.arange(j, j + TAIL_BLOCK) for j in paths])
                tic = time.monotonic()
                old = {s: short[f"truth_{s}"][-2:, sl] for s in FIELDS}
                start = -2 if args.stage == "check" else -1
                times = t[-2:] if args.stage == "check" else TIMES[RESTART:]
                eta, xi = old["eta"][start], old["xi"][start]
                if cpu:
                    # Keep one solve per worker even when JAX dispatches asynchronously.
                    grid = jnp.asarray(times)
                    with ThreadPoolExecutor(max_workers=batch) as pool:
                        waves = list(pool.map(
                            lambda e, x, depth: jax.block_until_ready(
                                reference(ti.State(e[None], x[None]), depth, grid)
                            ),
                            eta, xi, h[sl, None],
                        ))
                    result = {s: np.concatenate([w[s] for w in waves], axis=1) for s in FIELDS}
                elif args.cuda_batched and args.stage == "reference":
                    result = cuda_history(reference, {s: old[s][-1] for s in FIELDS}, h[sl], times,
                                          f"{family} M6 cases {i}:{end}")
                else:
                    state = ti.State(jnp.asarray(eta), jnp.asarray(xi))
                    result = jax.device_get(reference(state, jnp.asarray(h[sl]), jnp.asarray(times)))
                if args.stage == "check":
                    delta = {s: float(np.max(rel_l2(result[s][-1], old[s][-1]))) for s in FIELDS}
                    print(f"{family} M6 restart at t={t[-2]:g}, cases {i}:{end}: max relative "
                          f"differences at T=200 {delta}", flush=True)
                    if not all(v < 1e-8 for v in delta.values()):
                        raise ValueError("M6 restart does not reproduce the saved interval within 1e-8")
                else:
                    for block, path in enumerate(paths.values()):
                        columns = slice(block * TAIL_BLOCK, (block + 1) * TAIL_BLOCK)
                        snapshot(path, keep_existing=True, **{s: result[s][1:, columns] for s in FIELDS})
                    print(f"{family} M6 T=1000 cases {i}:{end} ({len(sl)} waves) saved in "
                          f"{time.monotonic()-tic:.1f}s", flush=True)
    if args.stage == "score":
        horizons = (250, 500, 750, 1000, 1250)
        errors = np.empty((len(horizons), len(ids)))
        truth_ok = np.empty((len(TIMES), len(ids)), dtype=bool)
        model_ok = np.empty_like(truth_ok)
        for start, model_path in model_paths.items():
            sl = slice(start, start + MODEL_BLOCK)
            with np.load(model_path) as model:
                np.testing.assert_array_equal(model["simulation_ids"], ids[sl])
                compact = "valid" in model
                np.testing.assert_array_equal(model["times"], TIMES[::250] if compact else TIMES)
                pred, pred_xi = model["eta"], model["xi"]
                valid = np.isfinite(pred).all(-1) & np.isfinite(pred_xi).all(-1) & (pred.min(-1) > -h[sl])
                if compact:
                    model_ok[:, sl] = model["valid"]
                    np.testing.assert_array_equal(model_ok[::250, sl], valid)
                else:
                    model_ok[:, sl] = valid
                    pred = pred[::250]
            tails = []
            for i in range(start, start + MODEL_BLOCK, TAIL_BLOCK):
                with np.load(REFERENCE / f"{family}_tail_{i:02d}.npz") as part:
                    tails.append({s: part[s] for s in FIELDS})
            eta, xi, q = (np.concatenate((short[f"truth_{s}"][:, sl],
                                         np.concatenate([a[s] for a in tails], axis=1))) for s in FIELDS)
            with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                energy = (np.pi / 1024) * np.sum(eta**2 + xi * q, axis=-1)
                drift = np.abs(energy - energy[:1]) / (np.abs(energy[:1]) + 1e-12)
                truth_ok[:, sl] = (np.isfinite(eta).all(-1) & np.isfinite(xi).all(-1) & np.isfinite(q).all(-1)
                                   & (eta.min(-1) > -h[sl]) & (drift <= TRUTH_DRIFT_TOL))
                errors[:, sl] = rel_l2(pred[1:], eta[250::250])
        truth_ok, model_ok = (np.logical_and.accumulate(a, axis=0) for a in (truth_ok, model_ok))
        stats = {}
        for j, error in zip(horizons, errors, strict=True):
            keep = truth_ok[j] & model_ok[j] & np.isfinite(error)
            e = error[keep]
            stats[str(int(TIMES[j]))] = dict(reference_valid=int(truth_ok[j].sum()), model_valid=int(model_ok[j].sum()),
                                             scored=int(keep.sum()), mean=float(e.mean()) if e.size else None,
                                             median=float(np.median(e)) if e.size else None,
                                             eta_errors=[float(v) if ok else None for v, ok in zip(error, keep, strict=True)])
        record = dict(family=family, simulation_ids=ids.tolist(), horizons=stats,
                      first_reference_invalid_t=[float(TIMES[np.argmax(~a)]) if not a.all() else None for a in truth_ok.T],
                      first_model_invalid_t=[float(TIMES[np.argmax(~a)]) if not a.all() else None for a in model_ok.T])
        (SCORES / f"{family}.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
        print(f"{family} T=1000: { {k:v for k,v in stats['1000'].items() if k != 'eta_errors'} }", flush=True)
