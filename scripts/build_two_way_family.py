"""Clone a built dataset and refill one family's row block so that a given share of its simulations is two-way.

The block keeps its size, simulation IDs and family IDs. It is refilled, in order, with every existing two-way
simulation, a random subset of the existing one-way simulations (an equal count per one-way group, each with its old
split), and newly generated two-way batches, which get train/validation/test at 80/10/10. stats.json is left out so
training recomputes normalization.

    uv run --no-sync scripts/build_two_way_family.py --family jonswap_tma --two-way-fraction 0.8 \
        --source outputs/paper_dataset_jonswap_slope_20261114/arrays \
        --batches outputs/twoway_dataset_20261120/generated/jonswap_tma \
        --output outputs/twoway_dataset_20261120/arrays_jonswap
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solver.gen_data.pipeline.types import PhysicalFamilyId  # noqa: E402

FIELDS = ("eta", "xi", "gxi", "depth", "time", "frame_index", "parameter_group_id", "dataset_split")


def two_way(group: str) -> bool:
    """Two-way JONSWAP/TMA seas, and Tanaka crests moving both ways."""
    tanaka = re.fullmatch(r"main_m(\d)_q(\d)", group)
    return group.endswith("__right_0p5") or (tanaka is not None and 0 < int(tanaka[2]) < int(tanaka[1]))


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--family", required=True)
parser.add_argument("--two-way-fraction", type=float, required=True)
parser.add_argument("--batches", type=Path, nargs="+", required=True, help="Generation roots holding batches/<family>/.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
rng = np.random.default_rng(args.seed)

source = {name: np.load(args.source / f"{name}.npy", mmap_mode="r") for name in FIELDS + ("family_id",)}
block = np.flatnonzero(source["family_id"] == int(PhysicalFamilyId[args.family.upper()]))
start, stop = int(block[0]), int(block[-1]) + 1
assert block.size == stop - start, "family rows must be contiguous"
sims = int(np.sum(source["frame_index"][start:stop] == 0))
frames = (stop - start) // sims
groups = np.asarray(source["parameter_group_id"][start:stop:frames]).astype(str)
is_two_way = np.array([two_way(g) for g in groups])
one_way_groups = sorted(set(groups[~is_two_way]))
keep_one_way = round((1 - args.two_way_fraction) * sims)
per_group, remainder = divmod(keep_one_way, len(one_way_groups))
kept = np.sort(np.concatenate([np.flatnonzero(is_two_way)] + [
    rng.choice(np.flatnonzero(groups == g), per_group + (i < remainder), replace=False)
    for i, g in enumerate(one_way_groups)]))
new_batches = sorted(p for root in args.batches for p in (root / "batches" / args.family).glob("batch_*.npz"))
print(f"{args.family}: {sims} simulations of {frames} frames; keeping {is_two_way.sum()} two-way and {keep_one_way} "
      f"one-way, {sims - kept.size} to come from {len(new_batches)} new batches", flush=True)

args.output.mkdir(parents=True)
for path in sorted(args.source.glob("*.npy")):
    subprocess.run(["cp", "--reflink=always", str(path), str(args.output / path.name)], check=True)
out = {name: np.load(args.output / f"{name}.npy", mmap_mode="r+") for name in FIELDS}

row = start
for sim in kept:
    rows = slice(start + sim * frames, start + (sim + 1) * frames)
    for name in FIELDS:
        out[name][row:row + frames] = source[name][rows]
    row += frames
for path in new_batches:
    with np.load(path) as batch:
        if "simulation_local_index" not in batch.files:
            continue
        local = batch["simulation_local_index"]
        end = row + local.size
        assert end <= stop, "more generated rows than the family block holds"
        assert all(two_way(g) for g in np.unique(batch["parameter_group_id"][local]).astype(str)), "one-way batch"
        for name in ("eta", "xi", "gxi"):
            values = batch[name]
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite {name} in {path}")
            out[name][row:end] = values
        for name in ("depth", "time", "frame_index"):
            out[name][row:end] = batch[name]
        out["parameter_group_id"][row:end] = batch["parameter_group_id"][local]
        split = rng.choice(np.array(["train", "validation", "test"]), int(local.max()) + 1, p=[0.8, 0.1, 0.1])
        out["dataset_split"][row:end] = split[local]
    row = end
assert row == stop, f"filled {row - start} rows of a {stop - start}-row block"
for array in out.values():
    array.flush()
final = np.asarray(out["parameter_group_id"][start:stop:frames]).astype(str)
print(f"{args.family}: rows {start}-{stop - 1} refilled in {args.output}; two-way share "
      f"{np.mean([two_way(g) for g in final]):.3f}")
