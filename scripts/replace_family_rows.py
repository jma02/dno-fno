"""Clone a built dataset and overwrite one family's contiguous row block with newly generated batches.

The clone is copy-on-write (XFS reflink). Simulation IDs, family IDs and splits of the block are kept; the
numerical fields, depth, time, frame index and parameter group are replaced in batch order. stats.json is left
out so training recomputes normalization from the new training rows.

    uv run --no-sync scripts/replace_family_rows.py --family stokes \
        --source outputs/paper_dataset_full_equal_tanaka_hard128_20260918/arrays \
        --batches outputs/paper_dataset_stokes_steep_20261104/generated/stokes_worker_* \
        --output outputs/paper_dataset_stokes_steep_20261104/arrays
"""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solver.gen_data.pipeline.types import PhysicalFamilyId  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--family", required=True)
parser.add_argument("--batches", type=Path, nargs="+", required=True, help="Generation roots holding batches/<family>/.")
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
args.output.mkdir(parents=True)
for path in sorted(args.source.glob("*.npy")):
    subprocess.run(["cp", "--reflink=always", str(path), str(args.output / path.name)], check=True)

family = np.load(args.output / "family_id.npy", mmap_mode="r")
block = np.flatnonzero(family == int(PhysicalFamilyId[args.family.upper()]))
start, stop = int(block[0]), int(block[-1]) + 1
assert block.size == stop - start, "family rows must be contiguous"
fields = {name: np.load(args.output / f"{name}.npy", mmap_mode="r+")
          for name in ("eta", "xi", "gxi", "depth", "time", "frame_index", "parameter_group_id")}
row = start
for path in sorted(p for root in args.batches for p in (root / "batches" / args.family).glob("batch_*.npz")):
    with np.load(path) as batch:
        if "simulation_local_index" not in batch.files:
            continue
        local = batch["simulation_local_index"]
        end = row + local.size
        assert end <= stop, "more generated rows than the family block holds"
        for name in ("eta", "xi", "gxi"):
            values = batch[name]
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite {name} in {path}")
            fields[name][row:end] = values
        for name in ("depth", "time", "frame_index"):
            fields[name][row:end] = batch[name]
        fields["parameter_group_id"][row:end] = batch["parameter_group_id"][local]
    row = end
assert row == stop, f"generated {row - start} rows for a {stop - start}-row block"
for array in fields.values():
    array.flush()
print(f"{args.family}: replaced rows {start}-{stop - 1} in {args.output}")
