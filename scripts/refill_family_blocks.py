"""Clone a built dataset and refill whole family row blocks with newly generated batches.

Each family's rows (wherever they sit) keep their count and family ID; every simulation in them is replaced, in batch
order, by the generated ones, which get fresh simulation IDs and train/validation/test at 80/10/10. Other families
are copied untouched. stats.json is left out so training recomputes normalization. Generate exactly the block's
simulation count per family (any mix of groups and seeds).

    uv run --no-sync scripts/refill_family_blocks.py \
        --source outputs/twoway_x2_dataset_20261124/arrays \
        --batches outputs/dataset_s004_20261202/generated/* \
        --families tanaka jonswap_tma --output outputs/dataset_s004_20261202/arrays
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solver.gen_data.pipeline.types import PhysicalFamilyId  # noqa: E402

FIELDS = ("eta", "xi", "gxi", "depth", "time", "frame_index", "simulation_id", "parameter_group_id", "dataset_split")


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

next_simulation_id = int(np.max(out["simulation_id"])) + 1
for family in args.families:
    block = np.flatnonzero(family_ids == int(PhysicalFamilyId[family.upper()]))
    filled = 0
    for path in sorted(p for root in args.batches for p in (root / "batches" / family).glob("batch_*.npz")):
        with np.load(path) as batch:
            if "simulation_local_index" not in batch.files:
                continue
            local = batch["simulation_local_index"]
            rows = block[filled:filled + local.size]
            assert rows.size == local.size, f"more generated {family} rows than its block holds"
            for name in ("eta", "xi", "gxi"):
                values = batch[name]
                if not np.isfinite(values).all():
                    raise ValueError(f"non-finite {name} in {path}")
                out[name][rows] = values
            for name in ("depth", "time", "frame_index"):
                out[name][rows] = batch[name]
            out["parameter_group_id"][rows] = batch["parameter_group_id"][local]
            split = rng.choice(np.array(["train", "validation", "test"]), int(local.max()) + 1, p=[0.8, 0.1, 0.1])
            out["dataset_split"][rows] = split[local]
            out["simulation_id"][rows] = next_simulation_id + local
            next_simulation_id += int(local.max()) + 1
        filled += local.size
    assert filled == block.size, f"filled {filled} rows of the {block.size}-row {family} block"
    groups = np.asarray(out["parameter_group_id"][block][np.asarray(out["frame_index"][block]) == 0])
    print(f"{family}: {block.size} rows refilled; {groups.size} simulations, two-way share "
          f"{np.mean([two_way(g) for g in groups.astype(str)]):.3f}", flush=True)
for array in out.values():
    array.flush()
