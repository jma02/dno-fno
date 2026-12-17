"""Extend the 32-case s004 test panel to T=1000 with the projected FB384 EMA and FP64 pad-8 M6.

Run the model stage on an Ada GPU after scoring the same EMA on the original 32 cases
per family at T=200. Each trajectory starts at t=0 and must reproduce its saved errors
through T=200. The score stage reuses the shared M6 archive. If it is missing, run
check and then reference to extend M6 from the saved T=200 states.
"""
import argparse
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from scripts.benchmark_classical import classical_hat  # noqa: E402
from scripts.classical_optimized import hero_network, optimized_rollout, pad_trunk  # noqa: E402
from solver.evals.eval_suite import FAMILY_CONFIGS, TRUTH_DRIFT_TOL  # noqa: E402
from solver.evals.model_rollout import load_run  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

jax.config.update("jax_enable_x64", True)
RUN = ROOT / "outputs/fb384_projected/epoch10/activation_precision"
OUT = RUN / "test_panel_s004_32_T1000"
REFERENCE = ROOT / "outputs/test_panel_s004_32_T1000/reference"
SHORT = ROOT / "outputs/test_panel_s004_32_T200"
TIMES = np.arange(1251, dtype=np.float64) * 0.8
BATCH = 16
FIELDS = ("eta", "xi", "gxi")


def rel_l2(actual: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.linalg.norm(actual - reference, axis=-1) / np.linalg.norm(reference, axis=-1)


def snapshot(path: Path, **arrays: np.ndarray) -> None:
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, allow_pickle=False, **arrays)
    temp.replace(path)


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", choices=("check", "model", "reference", "score"))
parser.add_argument("--families", nargs="+", default=list(FAMILY_CONFIGS), choices=FAMILY_CONFIGS)
args = parser.parse_args()
for folder in (OUT / "model", REFERENCE, OUT / "scores"):
    folder.mkdir(parents=True, exist_ok=True)

if args.stage == "model":
    hero = pad_trunk(load_run(RUN, checkpoint="weight_ema"))
    print(f"Scoring {RUN} EMA epoch {hero.epoch}", flush=True)

for family in args.families:
    cfg = FAMILY_CONFIGS[family]
    with np.load(SHORT / f"{family}_trajs.npz") as archive:
        short = {k: archive[k] for k in ("times", "depths", "simulation_ids", *(f"truth_{s}" for s in FIELDS))}
    t, h, ids = short["times"], short["depths"], short["simulation_ids"]
    np.testing.assert_array_equal(t, TIMES[:len(t)])
    model_path = OUT / "model" / f"{family}_trajs.npz"
    truth_path = REFERENCE / f"{family}_trajs.npz"

    if args.stage == "model" and not model_path.exists():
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
        eta, xi = [], []
        for i, sim_id in enumerate(ids):
            tic = time.monotonic()
            state = ti.State(*(jnp.asarray(short[f"truth_{s}"][0, i:i+1]) for s in ("eta", "xi")))
            e, x = map(np.asarray, predict(state, jnp.asarray(h[i:i+1])))
            np.testing.assert_array_equal(rel_l2(e[:len(t)], short["truth_eta"][:, i]), previous[:, i])
            eta.append(e)
            xi.append(x)
            ok = np.isfinite(e).all() and np.isfinite(x).all() and (e + h[i] > 0).all()
            print(f"{family} model {i+1}/{len(ids)} id={sim_id}: T=200 prefix exact; "
                  f"T=1000 finite and positive depth={ok}; {time.monotonic()-tic:.1f}s", flush=True)
        snapshot(model_path, times=TIMES, depths=h, simulation_ids=ids,
                 eta=np.stack(eta, axis=1), xi=np.stack(xi, axis=1))

    if args.stage in ("check", "reference") and not truth_path.exists():
        @jax.jit
        def reference(state: ti.State, depth: jax.Array, times: jax.Array) -> dict[str, jax.Array]:
            params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=6,
                                           pad_factor=8, filter_fraction=cfg.filter_fraction)
            fields = ti.rollout(state, times, params, save_gxi=False, substeps_per_interval=cfg.substeps,
                                method="gl2_if", implicit_iterations=4, zero_mean_xi=True)
            # Evaluate saved-frame Gxi one frame at a time: padding all 1001 frames together exhausts VRAM.
            def gxi(frame: tuple[jax.Array, jax.Array]) -> jax.Array:
                value = dno_series_eval(*frame, params.k, params.depth, 6, pad_factor=8)
                return ti.apply_lowpass(value, params.k, cfg.filter_fraction)

            return {**fields, "gxi": jax.lax.map(gxi, (fields["eta"], fields["xi"]))}

        chunks = []
        for i in range(0, len(h), BATCH):
            sl = slice(i, i+BATCH)
            path = REFERENCE / f"{family}_tail_{i:02d}.npz"
            if args.stage == "check" or not path.exists():
                tic = time.monotonic()
                old = {s: short[f"truth_{s}"][:, sl] for s in FIELDS}
                start = -2 if args.stage == "check" else -1
                times = t[-2:] if args.stage == "check" else TIMES[len(t)-1:]
                state = ti.State(jnp.asarray(old["eta"][start]), jnp.asarray(old["xi"][start]))
                values = reference(state, jnp.asarray(h[sl]), jnp.asarray(times))
                result = {s: np.asarray(values[s]) for s in FIELDS}
                if args.stage == "check":
                    delta = {s: float(np.max(rel_l2(result[s][-1], old[s][-1]))) for s in FIELDS}
                    print(f"{family} M6 restart at t={t[-2]:g}, cases {i}:{i+BATCH}: max relative "
                          f"differences at T=200 {delta}", flush=True)
                    if not all(v < 1e-8 for v in delta.values()):
                        raise ValueError("M6 restart does not reproduce the saved interval within 1e-8")
                else:
                    snapshot(path, **{s: result[s][1:] for s in FIELDS})
                    print(f"{family} M6 T=1000 cases {i}:{i+BATCH} saved; {time.monotonic()-tic:.1f}s", flush=True)
            chunks.append(path)
        if args.stage == "reference":
            extended = {}
            for s in FIELDS:
                blocks = []
                for path in chunks:
                    with np.load(path) as part:
                        blocks.append(part[s])
                extended[f"truth_{s}"] = np.concatenate((short[f"truth_{s}"], np.concatenate(blocks, axis=1)))
            snapshot(truth_path, times=TIMES, depths=h, simulation_ids=ids, **extended)

    if args.stage == "score":
        with np.load(truth_path) as truth, np.load(model_path) as model:
            for z in (model, truth):
                np.testing.assert_array_equal(z["simulation_ids"], ids)
                np.testing.assert_array_equal(z["times"], TIMES)
            eta, xi, q = (truth[f"truth_{s}"] for s in FIELDS)
            pred, pred_xi = model["eta"], model["xi"]
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            energy = (np.pi / 1024) * np.sum(eta**2 + xi * q, axis=-1)
            drift = np.abs(energy - energy[:1]) / (np.abs(energy[:1]) + 1e-12)
            truth_ok = (np.isfinite(eta).all(-1) & np.isfinite(xi).all(-1) & np.isfinite(q).all(-1)
                        & ((eta + h[:, None]).min(-1) > 0) & (drift <= TRUTH_DRIFT_TOL))
            model_ok = np.isfinite(pred).all(-1) & np.isfinite(pred_xi).all(-1) & ((pred + h[:, None]).min(-1) > 0)
            errors = rel_l2(pred, eta)
        truth_ok, model_ok = (np.logical_and.accumulate(a, axis=0) for a in (truth_ok, model_ok))
        stats = {}
        for j in (250, 500, 750, 1000, 1250):
            keep = truth_ok[j] & model_ok[j] & np.isfinite(errors[j])
            e = errors[j, keep]
            stats[str(int(TIMES[j]))] = dict(reference_valid=int(truth_ok[j].sum()), model_valid=int(model_ok[j].sum()),
                                             scored=int(keep.sum()), mean=float(e.mean()) if e.size else None,
                                             median=float(np.median(e)) if e.size else None,
                                             eta_errors=[float(v) if ok else None for v, ok in zip(errors[j], keep, strict=True)])
        record = dict(family=family, simulation_ids=ids.tolist(), horizons=stats,
                      first_reference_invalid_t=[float(TIMES[np.argmax(~a)]) if not a.all() else None for a in truth_ok.T],
                      first_model_invalid_t=[float(TIMES[np.argmax(~a)]) if not a.all() else None for a in model_ok.T])
        (OUT / "scores" / f"{family}.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
        print(f"{family} T=1000: { {k:v for k,v in stats['1000'].items() if k != 'eta_errors'} }", flush=True)
