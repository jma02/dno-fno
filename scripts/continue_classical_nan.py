"""Continue a classical NaN-sweep checkpoint for its sole surviving case, retaining its batch layout.

Example: CUDA_VISIBLE_DEVICES=1 uv run --no-sync scripts/continue_classical_nan.py --order 4 --until 5000
"""
import argparse
import json

from classical_nan_panel import BLOCK, OUT, ROOT, SUBSTEPS, advance
import jax.numpy as jnp
import numpy as np

from solver.solvers import time_integrator as ti

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--order", type=int, required=True)
parser.add_argument("--until", type=int, required=True)
args = parser.parse_args()
d = json.loads((OUT / f"M{args.order}.json").read_text())
cases = d["cases"]
row, = [i for i, case in enumerate(cases) if case["first_nan_t"] is None]
case = cases[row]
depths = np.empty(len(cases))
for family in {c["family"] for c in cases}:
    with np.load(ROOT / f"outputs/test_panel_s004_32_T200/{family}_trajs.npz") as panel:
        for i, c in enumerate(cases):
            if c["family"] == family:
                assert panel["simulation_ids"][c["index"]] == c["simulation_id"]
                depths[i] = panel["depths"][c["index"]]
h = jnp.asarray(depths)
source = OUT / f"M{args.order}.npz"
dest = OUT.parent / f"M{args.order}_{case['family']}_{case['index']}_T{args.until}"
dest.mkdir(exist_ok=True)
checkpoint = dest / "checkpoint.npz"
report = dest / "result.json"
if report.exists() and json.loads(report.read_text())["first_nan_t"] is not None:
    print(report.read_text())
    raise SystemExit

with np.load(checkpoint if checkpoint.exists() else source) as z:
    start = int(z["completed_frame"])
    state = ti.State(jnp.asarray(z["eta"]), jnp.asarray(z["xi"]))
if not checkpoint.exists():
    assert start * 0.8 == d["checked_through_t"] and d["horizon"] == d["checked_through_t"]
assert np.isfinite(state.eta[row]).all() and np.isfinite(state.xi[row]).all()
if args.until <= d["horizon"] or args.until % 4:
    parser.error("--until must be a multiple of four beyond the original horizon")
stop = args.until * 5 // 4
for begin in range(start, stop, BLOCK):
    end = min(begin + BLOCK, stop)
    grid = jnp.asarray(np.arange(begin, end+1, dtype=np.float64) * 0.8)
    updated, flags = advance(state, h, grid, args.order)
    nan = np.asarray(flags)[:, :, row].ravel()
    hit = np.flatnonzero(nan)
    first = (begin*SUBSTEPS + 1 + int(hit[0])) / 100 if hit.size else None
    if first is not None:
        # Repeat the triggering block directly from the last good checkpoint.
        _, replay = advance(state, h, grid, args.order)
        np.testing.assert_array_equal(np.asarray(replay)[:, :, row].ravel(), nan)
    else:
        assert np.isfinite(updated.eta[row]).all() and np.isfinite(updated.xi[row]).all()
    result = dict(order=args.order, family=case["family"], case=case["index"], simulation_id=case["simulation_id"],
                  from_t=d["horizon"], horizon=args.until, dt=0.01, first_nan_t=first,
                  no_nan_through_t=round(first-0.01, 2) if first is not None else end*0.8)
    tmp = report.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(report)
    print(json.dumps(result), flush=True)
    if first is not None:
        break
    state = updated
    stage = checkpoint.with_suffix(".tmp.npz")
    np.savez(stage, eta=np.asarray(state.eta), xi=np.asarray(state.xi), completed_frame=end)
    stage.replace(checkpoint)
