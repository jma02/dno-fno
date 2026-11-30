"""Truth-only test panel: --n-ics stratified test-split cases of one family, rolled out to T = 200 with the paper's
reference protocol (FP64 GL2, four iterations, M6 with 8x padding: eval_suite's default truth backend) in batches of
--batch cases, saved in eval_suite's <family>_trajs.npz layout so the panel scorers (scripts/eval_classical_panel.py,
final-paper-plots/error_vs_time.py) read it unchanged. The cases of an earlier panel (--exclude) are left out of the
selection. Cases whose truth fails eval_suite's validity gate (non-finite, or |H(t) - H(0)| / H(0) > 1e-3) are dropped
and listed in <family>_summary.json.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/build_test_panel.py --family jonswap_tma \
        --dataset outputs/twoway_x2_dataset_20261124/arrays --n-ics 1024 \
        --exclude outputs/test_panel_x2_32_T200/jonswap_tma_trajs.npz --output outputs/test_panel_x2_1024_T200
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # the GPUs are shared with training
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.eval_suite import (FAMILY_CONFIGS, _load_paper_dataset_ics, _truth_protocol,  # noqa: E402
                                     compute_metrics, truth_rollout_batched)

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--family", required=True, choices=list(FAMILY_CONFIGS))
parser.add_argument("--dataset", type=Path, required=True, help="Paper dataset arrays whose test split is sampled.")
parser.add_argument("--n-ics", type=int, default=1024)
parser.add_argument("--exclude", type=Path, nargs="*", default=[],
                    help="Earlier panels' <family>_trajs.npz; their cases are not selected.")
parser.add_argument("--batch", type=int, default=16, help="Cases per pad-8 truth rollout (32 runs out of memory).")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
cfg = FAMILY_CONFIGS[args.family]
ics, source, nx, length = _load_paper_dataset_ics(
    args.dataset, args.family, args.n_ics, "stratified",
    exclude_simulation_ids=np.concatenate([np.load(path)["simulation_ids"] for path in args.exclude]) if args.exclude
    else ())
times = np.arange(0.0, cfg.tmax + 0.5 * cfg.dt, cfg.dt)
print(f"[{args.family}] {len(ics)} cases, {len(times)} frames", flush=True)
chunks = []
for start in range(0, len(ics), args.batch):
    chunks.append(truth_rollout_batched(ics[start:start + args.batch], jnp.asarray(times), nx, length, cfg))
    print(f"[{args.family}] {start + len(ics[start:start + args.batch])}/{len(ics)} cases, "
          f"{sum(chunk['wall_s'] for chunk in chunks):.0f} s", flush=True)
fields = {name: np.concatenate([chunk[name] for chunk in chunks], axis=1) for name in ("eta", "xi", "gxi")}
wall = sum(chunk["wall_s"] for chunk in chunks)
gate = compute_metrics(fields, fields, times, length)["_arrays"]  # the truth validity gate; truth stands in as pred
keep = np.flatnonzero(gate["truth_valid"])
kept = [ics[i] for i in keep]
args.output.mkdir(parents=True, exist_ok=True)
np.savez(args.output / f"{args.family}_trajs.npz", times=times,
         depths=np.asarray([ic.depth for ic in kept], dtype=np.float64),
         simulation_ids=np.asarray([ic.simulation_id for ic in kept], dtype=np.int64),
         **{f"truth_{name}": values[:, keep] for name, values in fields.items()},
         energy_drift_truth=gate["energy_drift_truth"][:, keep], truth_valid=np.ones(keep.size, dtype=bool),
         truth_protocol_json=np.asarray(_truth_protocol(args.family, cfg, nx=nx, length=length, ics=kept)))
source["selected_parameter_group_ids"] = [source["selected_parameter_group_ids"][i] for i in keep]
(args.output / f"{args.family}_summary.json").write_text(json.dumps({
    "evaluation_source": source, "excluded_panels": [str(path) for path in args.exclude], "n_ics_selected": len(ics),
    "truth_invalid_simulation_ids": [ics[i].simulation_id for i in np.flatnonzero(~gate["truth_valid"])],
    "truth_wall_s": wall}, indent=1))
print(f"[{args.family}] kept {keep.size}/{len(ics)} truth-valid cases, truth wall {wall:.0f} s", flush=True)
