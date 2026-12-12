"""Truth-only panel: --n-ics cases of one family from the dataset's --split (test, or validation for a tuning panel),
spread evenly over parameter groups (--selection stratified) or in proportion to them (uniform), rolled out to T = 200
with the paper's reference protocol (FP64 GL2, four iterations, M6 with 8x padding: eval_suite's default truth
backend) in batches of --batch cases, saved in eval_suite's <family>_trajs.npz layout so the panel scorers
(scripts/eval_classical_panel.py, final-paper-plots/error_vs_time.py) read it unchanged. The cases of an earlier panel
(--exclude) are left out of the selection. Cases whose truth fails eval_suite's validity gate (non-finite, or |H(t) - H(0)| / H(0) > 1e-3) are dropped
and listed in <family>_summary.json. Each finished batch is saved under <output>/<family>_chunks, so rerunning a build
that died resumes after its last finished batch; the folder is removed once the panel is written.
The test-only families draw from their samplers (--seed) on the dataset grid instead of reading a dataset: hump, the
shallow-water Gaussian humps released from rest (solver/gen_data/hump_sampling.py), and focused, the focused rogue-wave groups
(solver/gen_data/focused_group_sampling.py). For the 32 focused groups, follow this T=200 build with
scripts/eval_focused_horizon.py to recover the common valid interval and individual crest times.

    CUDA_VISIBLE_DEVICES=0 uv run --no-sync scripts/build_test_panel.py --family jonswap_tma \
        --dataset outputs/twoway_x2_dataset_20261124/arrays --n-ics 1024 \
        --exclude outputs/test_panel_x2_32_T200/jonswap_tma_trajs.npz --output outputs/test_panel_x2_1024_T200
"""
import argparse
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")  # the GPUs are shared with training
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.eval_suite import (FAMILY_CONFIGS, HELD_OUT_FAMILY_CONFIGS, IC,  # noqa: E402
                                     _load_paper_dataset_ics, _truth_protocol, compute_metrics, truth_rollout_batched)
from solver.gen_data.focused_group_sampling import sample_focused_groups  # noqa: E402
from solver.gen_data.hump_sampling import sample_humps  # noqa: E402
from solver.gen_data.pipeline.types import DatasetSplit  # noqa: E402

jax.config.update("jax_enable_x64", True)
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--family", required=True, choices=[*FAMILY_CONFIGS, *HELD_OUT_FAMILY_CONFIGS])
parser.add_argument("--dataset", type=Path,
                    help="Paper dataset arrays whose --split is sampled (not read for the test-only families).")
parser.add_argument("--seed", type=int, default=20261211, help="Test-only family parameter draws.")
parser.add_argument("--split", type=DatasetSplit, default=DatasetSplit.TEST,
                    choices=[DatasetSplit.TEST, DatasetSplit.VALIDATION])
parser.add_argument("--selection", default="stratified", choices=["stratified", "uniform"])
parser.add_argument("--n-ics", type=int, default=1024)
parser.add_argument("--exclude", type=Path, nargs="*", default=[],
                    help="Earlier panels' <family>_trajs.npz; their cases are not selected.")
parser.add_argument("--batch", type=int, default=16, help="Cases per pad-8 truth rollout (32 runs out of memory).")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
cfg = (FAMILY_CONFIGS | HELD_OUT_FAMILY_CONFIGS)[args.family]
if args.family in HELD_OUT_FAMILY_CONFIGS:
    nx, length = 1024, 2 * np.pi
    cases, etas, xis = {"hump": sample_humps, "focused": sample_focused_groups}[args.family](
        args.n_ics, args.seed, nx, length)
    ics = [IC(eta=eta, xi=xi, depth=float(case["depth"]), simulation_id=index)
           for index, (case, eta, xi) in enumerate(zip(cases, etas, xis, strict=True))]
    source = {"kind": "test_only_sampler", "family": args.family, "seed": args.seed,
              "selected_parameter_group_ids": [str(case["group"]) for case in cases],
              "cases_by_simulation_id": dict(enumerate(cases))}
else:
    ics, source, nx, length = _load_paper_dataset_ics(
        args.dataset, args.family, args.n_ics, args.selection,
        exclude_simulation_ids=np.concatenate([np.load(path)["simulation_ids"] for path in args.exclude])
        if args.exclude else (), split=args.split)
times = np.arange(0.0, cfg.tmax + 0.5 * cfg.dt, cfg.dt)
print(f"[{args.family}] {len(ics)} cases, {len(times)} frames", flush=True)
chunks = []
for start in range(0, len(ics), args.batch):
    batch = ics[start:start + args.batch]
    ids = np.asarray([ic.simulation_id for ic in batch])
    path = args.output / f"{args.family}_chunks/{start:05d}.npz"  # finished batches: a crashed build resumes from them
    chunk = dict(np.load(path)) if path.exists() else {}
    if not np.array_equal(chunk.get("simulation_ids", ()), ids):
        chunk = {"simulation_ids": ids, **truth_rollout_batched(batch, jnp.asarray(times), nx, length, cfg)}
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **chunk)
    chunks.append(chunk)
    print(f"[{args.family}] {start + len(batch)}/{len(ics)} cases, "
          f"{sum(chunk['wall_s'] for chunk in chunks):.0f} s", flush=True)
fields = {name: np.concatenate([chunk[name] for chunk in chunks], axis=1) for name in ("eta", "xi", "gxi")}
wall = sum(chunk["wall_s"] for chunk in chunks)
gate = compute_metrics(fields, fields, times, length)["_arrays"]  # the truth validity gate; truth stands in as pred
keep = np.flatnonzero(gate["truth_valid"])
kept = [ics[i] for i in keep]
args.output.mkdir(parents=True, exist_ok=True)
np.savez(args.output / f"{args.family}_trajs.npz", allow_pickle=False, times=times,
         depths=np.asarray([ic.depth for ic in kept], dtype=np.float64),
         simulation_ids=np.asarray([ic.simulation_id for ic in kept], dtype=np.int64),
         **{f"truth_{name}": values[:, keep] for name, values in fields.items()},
         energy_drift_truth=gate["energy_drift_truth"][:, keep], truth_valid=np.ones(keep.size, dtype=bool),
         truth_protocol_json=np.asarray(_truth_protocol(args.family, cfg, nx=nx, length=length, ics=kept)))
source["selected_parameter_group_ids"] = np.asarray(source["selected_parameter_group_ids"])[keep].tolist()
(args.output / f"{args.family}_summary.json").write_text(json.dumps({
    "evaluation_source": source, "excluded_panels": [str(path) for path in args.exclude], "n_ics_selected": len(ics),
    "truth_invalid_simulation_ids": [ics[i].simulation_id for i in np.flatnonzero(~gate["truth_valid"])],
    "truth_wall_s": wall}, indent=1))
shutil.rmtree(args.output / f"{args.family}_chunks")
print(f"[{args.family}] kept {keep.size}/{len(ics)} truth-valid cases, truth wall {wall:.0f} s", flush=True)
