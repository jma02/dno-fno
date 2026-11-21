"""Clone a built dataset and refill whole family row blocks with newly generated batches.

Each block keeps its size, simulation IDs and family IDs; every simulation in it is replaced, in batch order, by the
generated ones, which get train/validation/test at 80/10/10. stats.json is left out so training recomputes
normalization. Generate exactly the block's simulation count per family (any mix of groups and seeds).

    uv run --no-sync scripts/refill_family_blocks.py \
        --source outputs/paper_dataset_jonswap_slope_20261114/arrays \
        --batches outputs/kernel_dataset_20261121/generated/* \
        --families tanaka benjamin_feir jonswap_tma --output outputs/kernel_dataset_20261121/arrays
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
parser.add_argument("--families", nargs="+", required=True)
parser.add_argument("--batches", type=Path, nargs="+", required=True, help="Generation roots holding batches/<family>/.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
rng = np.random.default_rng(args.seed)

family_ids = np.load(args.source / "family_id.npy", mmap_mode="r")
args.output.mkdir(parents=True)
for path in sorted(args.source.glob("*.npy")):
    subprocess.run(["cp", "--reflink=always", str(path), str(args.output / path.name)], check=True)
out = {name: np.load(args.output / f"{name}.npy", mmap_mode="r+") for name in FIELDS}

for family in args.families:
    block = np.flatnonzero(family_ids == int(PhysicalFamilyId[family.upper()]))
    start, stop = int(block[0]), int(block[-1]) + 1
    assert block.size == stop - start, "family rows must be contiguous"
    row = start
    for path in sorted(p for root in args.batches for p in (root / "batches" / family).glob("batch_*.npz")):
        with np.load(path) as batch:
            if "simulation_local_index" not in batch.files:
                continue
            local = batch["simulation_local_index"]
            end = row + local.size
            assert end <= stop, f"more generated {family} rows than its block holds"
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
    assert row == stop, f"filled {row - start} rows of the {stop - start}-row {family} block"
    groups = np.asarray(out["parameter_group_id"][start:stop][np.asarray(out["frame_index"][start:stop]) == 0])
    print(f"{family}: rows {start}-{stop - 1} refilled; {groups.size} simulations, two-way share "
          f"{np.mean([two_way(g) for g in groups.astype(str)]):.3f}", flush=True)
for array in out.values():
    array.flush()
