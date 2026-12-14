"""Recover all original focused groups without scoring against a failed M6 trajectory.

After scripts/build_test_panel.py --family focused --n-ics 32 --output outputs/focused_test_panel_32_T200,
run on a GPU:
    uv run --no-sync scripts/eval_focused_horizon.py
    uv run --no-sync temp-paper-plots/held_out_errors.py --family focused
    uv run --no-sync final-paper-plots/held_out_profiles.py --family focused --plot-only

Use --optimized for the runtime figure: score the timed, unpadded M1-M6 implementations
against the same pad-8 M6 reference, separately from the pad-8 truncation study.

The shared horizon ends one saved frame before the first M6 failure. The second comparison
uses the highest sampled M6 crest within each uninterrupted valid prefix, not a peak of the
prediction, and not necessarily the imposed linear focus. Neither endpoint uses model errors.
"""
import argparse
import json
import os
import sys
import time
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import Any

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
from solver.evals.eval_suite import (  # noqa: E402
    HELD_OUT_FAMILY_CONFIGS, IC, TRUTH_DRIFT_TOL, _truth_protocol, compute_metrics, truth_rollout_batched,
)
from solver.evals.model_rollout import load_run  # noqa: E402
from solver.gen_data.focused_group_sampling import ROGUE_CREST_OVER_HS, sample_focused_groups  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402

jax.config.update("jax_enable_x64", True)
ORIGINAL = ROOT / "outputs/focused_test_panel_32_T200"
OUT = ROOT / "outputs/focused_horizon_32"
TAG = "s004_c45_had0_normuon_fb_d384_e10_f32"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--reference-only", action="store_true", help="Build the shortened panel without running predictors.")
parser.add_argument("--optimized", action="store_true", help="Score the batch-one CUDA classical solvers used for timing.")
args = parser.parse_args()
cfg = HELD_OUT_FAMILY_CONFIGS["focused"]
nx, length = 1024, 2 * np.pi
OUT.mkdir(exist_ok=True)
summary = json.loads((ORIGINAL / "focused_summary.json").read_text())
source = summary["evaluation_source"]
cases, eta0, xi0 = sample_focused_groups(summary["n_ics_selected"], source["seed"], nx, length)
ics = [IC(eta0[i], xi0[i], float(c["depth"]), i) for i, c in enumerate(cases)]
ids = np.arange(len(ics))
depths = np.array([ic.depth for ic in ics])
with np.load(ORIGINAL / "focused_trajs.npz") as z:
    times, kept = z["times"], z["simulation_ids"]
    fields = {k: np.empty((len(times), len(ics), nx)) for k in ("eta", "xi", "gxi")}
    for k, values in fields.items():
        values[:, kept] = z[f"truth_{k}"]
    np.testing.assert_array_equal(eta0[kept], fields["eta"][0, kept])
    np.testing.assert_allclose(xi0[kept], fields["xi"][0, kept], rtol=0, atol=1e-17)

# The T=200 builder discarded the failed trajectories. Replay just those and one retained control.
missing = np.asarray(summary["truth_invalid_simulation_ids"], dtype=int)
control = max(kept, key=lambda i: float(cases[i]["amplitude"]) * float(cases[i]["peak_wavenumber"]))
replay_ids = np.append(missing, control)
cache = OUT / "replay.npz"
if not cache.exists():
    replay = truth_rollout_batched([ics[i] for i in replay_ids], jnp.asarray(times), nx, length, cfg)
    np.savez(cache, allow_pickle=False, simulation_ids=replay_ids, times=times, **replay)
with np.load(cache) as z:
    np.testing.assert_array_equal(z["simulation_ids"], replay_ids)
    np.testing.assert_array_equal(z["times"], times)
    for k, values in fields.items():
        replayed = z[k]
        np.testing.assert_allclose(replayed[:, -1], values[:, control], atol=1e-12, rtol=1e-9)
        values[:, missing] = replayed[:, :-1]

metrics = compute_metrics(fields, fields, times, length)["_arrays"]
drift = metrics["energy_drift_truth"]
valid = np.isfinite(drift) & (np.abs(drift) <= TRUTH_DRIFT_TOL)
for values in fields.values():
    valid &= np.isfinite(values).all(-1)
valid &= fields["eta"].min(-1) + depths > 0
valid = np.logical_and.accumulate(valid, axis=0)
np.testing.assert_array_equal(np.flatnonzero(valid[-1]), kept)
last = valid.sum(0) - 1
end = int(last.min())
if end < 1:
    raise ValueError("No nonzero common valid horizon")
prefix = slice(end + 1)
crests = np.where(valid, fields["eta"].max(-1), -np.inf)
peak = crests.argmax(0)
hs = 4 * fields["eta"][0].std(-1)
np.savez(OUT / "focused_trajs.npz", allow_pickle=False, times=times[prefix], depths=depths, simulation_ids=ids,
         **{f"truth_{k}": values[prefix] for k, values in fields.items()},
         crest_eta=fields["eta"][peak, ids], crest_frame=peak,
         truth_valid=valid[end], energy_drift_truth=drift[prefix],
         truth_protocol_json=np.asarray(_truth_protocol("focused", replace(cfg, tmax=float(times[end])),
                                                       nx=nx, length=length, ics=ics)))
source["selected_parameter_group_ids"] = [c["group"] for c in cases]
for i in ids:
    c = source["cases_by_simulation_id"][str(i)]
    c.update(last_valid_t=float(times[last[i]]), crest_t=float(times[peak[i]]),
             crest_over_initial_hs=float(crests[peak[i], i] / hs[i]))
info = dict(evaluation_source=source, n_ics_selected=len(ics), truth_invalid_simulation_ids=[],
            tmax=float(times[end]), first_invalid_t=float(times[end+1]) if end+1 < len(times) else None,
            first_invalid_ids=ids[last == end].tolist() if end+1 < len(times) else [], original_tmax=float(times[-1]),
            original_invalid_ids=missing.tolist(), drift_limit=TRUTH_DRIFT_TOL,
            rogue_threshold=ROGUE_CREST_OVER_HS,
            rogue_by_tmax=int(np.sum(crests[prefix].max(0) >= ROGUE_CREST_OVER_HS * hs)),
            rogue_at_crest=int(np.sum(crests[peak, ids] >= ROGUE_CREST_OVER_HS * hs)))
(OUT / "focused_summary.json").write_text(json.dumps(info, indent=1, allow_nan=False) + "\n")
print(f"All {len(ics)} references valid to {times[end]:g}; highest valid crests at "
      f"{times[peak].min():g} to {times[peak].max():g}", flush=True)
if args.reference_only:
    sys.exit(0)

# Use the same frame-zero states and one rollout per method for both scores.
grid = jnp.asarray(times[:max(end, int(peak.max()))+1])
h = jnp.asarray(depths)
initial = ti.State(jnp.asarray(fields["eta"][0]), jnp.asarray(fields["xi"][0]))
hero = pad_trunk(load_run(ROOT / f"outputs/c27_nested_b16_{TAG}", checkpoint="best_weight_ema",
                          checkpoint_dir=ROOT / f"outputs/jonswap_slope_panel_20261114/{TAG}_ckpts/epoch10"))


@partial(jax.jit, static_argnames=("method",))
def predict(state: ti.State, depth: jax.Array, method: str) -> jax.Array:
    order = 1 if method == "hero" else int(method)
    p = ti.make_solver_params(nx, length, depth[:, None], dno_order=order, pad_factor=1, filter_fraction=cfg.filter_fraction)
    saved = partial(classical_hat, k=p.k[:513], g0=p.g0[..., :513], nx=nx, order=order, pad_factor=1,
                    backend="interleaved_cufftdx", precision="fp64")
    network = hero_network(hero, jnp.log(depth)) if method == "hero" else None
    return optimized_rollout(state, grid, params=p, substeps=cfg.substeps, predict_hat=saved,
                             network=network, nnet=64)["eta"][:, 0]


classical = "classical_optimized" if args.optimized else "classical"
methods = ("hero", "3", "1", "2", "4", "5") + (("6",) if args.optimized else ())
for method in methods:
    folder = OUT / (TAG if method == "hero" else classical)
    folder.mkdir(exist_ok=True)
    path = folder / "focused.json"
    scores: dict[str, Any] = json.loads(path.read_text()) if path.exists() else dict(
        family="focused", frames=end+1, orders={})
    if method in scores["orders"]:
        continue
    tic = time.monotonic()
    if method == "hero" or args.optimized:
        eta = np.stack([np.asarray(predict(ti.State(initial.eta[i:i+1], initial.xi[i:i+1]), h[i:i+1], method))
                        for i in ids], axis=1)
        if method == "hero":
            np.save(OUT / TAG / "eta.npy", eta)
    else:
        params = ti.make_solver_params(nx, length, h[:, None], dno_order=int(method), pad_factor=8,
                                       filter_fraction=cfg.filter_fraction)
        eta = np.asarray(ti.rollout(initial, grid, params, save_gxi=False, substeps_per_interval=cfg.substeps,
                                    method="gl2_if", implicit_iterations=4, zero_mean_xi=True)["eta"])
    record = {}
    for label, frame in (("terminal", np.full(len(ids), end)), ("crest", peak)):
        truth = fields["eta"][frame, ids]
        predicted = eta[frame, ids]
        ok = np.isfinite(predicted).all(-1) & (predicted.min(-1) + depths > 0)
        errors = np.linalg.norm(predicted - truth, axis=1) / np.linalg.norm(truth, axis=1)
        record[f"{label}_eta_errors"] = [float(e) if good else None for e, good in zip(errors, ok, strict=True)]
        print(f"{method} {label}: {ok.sum()}/{len(ics)} finite, median {np.median(errors[ok]):.6g}", flush=True)
    scores["orders"][method] = record
    path.write_text(json.dumps(scores, indent=1, allow_nan=False) + "\n")
    print(f"{method} wall {time.monotonic()-tic:.1f}s", flush=True)
