"""Clone a built dataset and append newly generated batches as extra rows (more simulations per family).

The clone is a reflink copy; each .npy is then grown in place (rows appended, header shape rewritten), so the existing
rows are never rewritten. Appended rows get fresh per-row simulation IDs and train/validation/test at 80/10/10 per
simulation. stats.json is left out so training recomputes normalization.

    uv run --no-sync scripts/append_generated_rows.py --source outputs/kernel_dataset_20261121/arrays \
        --batches outputs/twoway_x2_dataset_20261124/generated/* --output outputs/twoway_x2_dataset_20261124/arrays
"""

import argparse
import io
import subprocess
from pathlib import Path

import numpy as np
import numpy.lib.format as npy

ROW_FIELDS = ("eta", "xi", "gxi", "depth", "time", "frame_index", "parameter_group_id", "dataset_split", "family_id",
              "simulation_id")

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--source", type=Path, required=True)
parser.add_argument("--batches", type=Path, nargs="+", required=True, help="Generation roots holding batches/<family>/.")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()
rng = np.random.default_rng(args.seed)

paths = sorted(p for root in args.batches for p in root.glob("batches/*/batch_*.npz"))
paths = [p for p in paths if "simulation_local_index" in np.load(p).files]
added = sum(np.load(p)["simulation_local_index"].size for p in paths)

args.output.mkdir(parents=True)
for path in sorted(args.source.glob("*.npy")):
    subprocess.run(["cp", "--reflink=always", str(path), str(args.output / path.name)], check=True)

files, dtypes, widths = {}, {}, {}
for name in ROW_FIELDS:
    handle = open(args.output / f"{name}.npy", "r+b")
    npy.read_magic(handle)
    shape, fortran, dtype = npy.read_array_header_1_0(handle)
    header_end = handle.tell()
    grown = io.BytesIO()
    npy.write_array_header_1_0(grown, {"shape": (shape[0] + added, *shape[1:]), "fortran_order": fortran,
                                       "descr": npy.dtype_to_descr(dtype)})
    assert len(grown.getvalue()) == header_end, f"{name}: grown header changes length"
    handle.seek(0)
    handle.write(grown.getvalue())
    handle.seek(0, io.SEEK_END)
    files[name], dtypes[name], widths[name] = handle, dtype, shape[0]
next_id = int(np.load(args.source / "simulation_id.npy", mmap_mode="r").max()) + 1

for path in paths:
    with np.load(path) as batch:
        local = batch["simulation_local_index"]
        if not all(np.isfinite(batch[name]).all() for name in ("eta", "xi", "gxi")):
            raise ValueError(f"non-finite field in {path}")
        split = rng.choice(np.array(["train", "validation", "test"]), int(local.max()) + 1, p=[0.8, 0.1, 0.1])
        rows = {name: batch[name] for name in ("eta", "xi", "gxi", "depth", "time", "frame_index")}
        rows |= {"parameter_group_id": batch["parameter_group_id"][local], "dataset_split": split[local],
                 "family_id": np.full(local.size, batch["family_id"]),
                 "simulation_id": np.arange(next_id, next_id + local.size)}
    next_id += local.size
    for name, values in rows.items():
        files[name].write(np.ascontiguousarray(values, dtype=dtypes[name]).tobytes())
for name, handle in files.items():
    handle.close()
    rows = np.load(args.output / f"{name}.npy", mmap_mode="r").shape[0]
    assert rows == widths[name] + added, f"{name}: {rows} rows after append"
print(f"appended {added} rows from {len(paths)} batches; {widths['eta'] + added} rows total", flush=True)
