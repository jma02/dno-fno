"""Combine saved NPZ simulations into NumPy arrays with train/validation/test splits."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import NDArray

from solver.gen_data.pipeline.batch_storage import load_completed_batch
from solver.gen_data.pipeline.types import PhysicalFamilyId

# Original trajectory count per family, extra Tanaka and JONSWAP trajectories
# per family, and snapshots per trajectory in the published array layout.
_PAPER_COUNTS = (18_432, 14_746, 200)


class _PaperTrajectories:
    """Recreate the trajectory blocks and split streams of the FB384 arrays."""

    def __init__(self) -> None:
        original, added, frames = _PAPER_COUNTS
        self.base, self.extra = original * frames, added * frames
        # Benjamin–Feir followed 18,554 attempted Tanaka draws in the first
        # split stream. Its IDs follow Stokes and the original Tanaka block.
        self.bf_rng = np.random.default_rng(0)
        self.bf_rng.random(18_554)
        self.bf_id = self.base + original
        # Replacing Tanaka and JONSWAP restarted the stream. The extension
        # reserved one ID per extra row, so the replacement IDs begin here.
        self.replacement_rng = np.random.default_rng(0)
        self.replacement_id = self.base + 3 * original + 2 * self.extra

    def assign(
        self, family: PhysicalFamilyId, first_row: int, local_index: NDArray[np.int32]
    ) -> tuple[NDArray[np.int64], NDArray[np.int32], NDArray[np.str_]]:
        # The original four equal blocks were extended with JONSWAP then
        # Tanaka. One Tanaka batch can straddle its two blocks.
        rows = np.arange(first_row, first_row + len(local_index), dtype=np.int64)
        if family == PhysicalFamilyId.TANAKA:
            rows[rows >= 2 * self.base] += 2 * self.base + self.extra
        else:
            rows -= self.extra

        # Rejections before the last accepted draw consume an ID and a split.
        span = int(local_index[-1]) + 1
        if family == PhysicalFamilyId.BENJAMIN_FEIR:
            simulation_ids = self.bf_id + local_index
            self.bf_id += span
            rng = self.bf_rng
        else:
            simulation_ids = self.replacement_id + local_index
            self.replacement_id += span
            rng = self.replacement_rng
        splits = rng.choice(["train", "validation", "test"], span, p=[0.8, 0.1, 0.1])
        return rows, simulation_ids, splits[local_index]


def build_dataset(
    root: Path,
    batches: Sequence[Path],
    *,
    seed: int = 42,
    validation_fraction: float = 0.1,
    test_fraction: float = 0.1,
    length: float = 2.0 * math.pi,
    paper_layout: bool = False,
) -> Path:
    """Split simulations once and save their snapshots as training rows."""
    if not (
        0 <= validation_fraction <= 1
        and 0 <= test_fraction <= 1
        and validation_fraction + test_fraction <= 1
    ):
        raise ValueError(
            "validation/test fractions must be nonnegative and sum to at most one"
        )
    root = root.expanduser().resolve()
    if root.exists():
        raise FileExistsError(f"dataset output already exists: {root}")
    batches = tuple(sorted(path.resolve() for path in batches))
    if len(set(batches)) != len(batches):
        raise ValueError("a completed batch must not appear twice")

    total_rows = 0
    total_simulations = 0
    spatial_size: int | None = None
    group_width = 0
    run_directories: dict[tuple[PhysicalFamilyId, int], Path] = {}
    paper_batches: list[tuple[PhysicalFamilyId, int, Path]] = []
    family_rows = dict.fromkeys(PhysicalFamilyId, 0)
    # Size the final arrays without loading every numerical field twice.
    for path in batches:
        with np.load(path, allow_pickle=False) as batch:
            run = (
                PhysicalFamilyId(int(batch["family_id"])),
                int(batch["seed"]),
            )
            if run_directories.setdefault(run, path.parent) != path.parent:
                raise ValueError(
                    "separate generation directories must use distinct family/seed pairs"
                )
            group_width = max(group_width, max(map(len, batch["parameter_group_id"])))
            if "simulation_local_index" not in batch:
                continue
            local_indices = batch["simulation_local_index"]
            total_rows += local_indices.size
            if paper_layout:
                family, worker = run
                # Stokes workers ran in seed order. Tanaka and JONSWAP used
                # one-way batches first, then two-way (the lower seed).
                family_rows[family] += local_indices.size
                priority = worker if family == PhysicalFamilyId.STOKES else -worker
                paper_batches.append((family, priority, path))
            else:
                total_simulations += np.unique(local_indices).size
            if spatial_size is None:
                spatial_size = batch["eta"].shape[1]
    if spatial_size is None:
        raise ValueError("a dataset must contain at least one accepted row")

    trajectories = None
    if paper_layout:
        if (seed, validation_fraction, test_fraction) != (42, 0.1, 0.1):
            raise ValueError("the paper layout uses fixed split settings")
        trajectories = _PaperTrajectories()
        base, extra = trajectories.base, trajectories.extra
        if list(family_rows.values()) != [base, base + extra, base, base + extra]:
            raise ValueError(f"incomplete paper dataset, got row counts {family_rows}")
        batches = tuple(path for _, _, path in sorted(paper_batches))
        group_width = max(group_width, 32)
        # Only Stokes retained the original permutation.
        total_simulations = base

    # Assign each simulation once. Its snapshots never cross split boundaries.
    order = np.random.default_rng(seed).permutation(total_simulations)
    validation_count = int(total_simulations * validation_fraction)
    test_count = int(total_simulations * test_fraction)
    train_count = total_simulations - validation_count - test_count
    splits = np.full(total_simulations, "train", dtype="U10")
    splits[order[train_count : train_count + validation_count]] = "validation"
    splits[order[train_count + validation_count :]] = "test"

    root.parent.mkdir(parents=True, exist_ok=True)
    # Publish the directory only when every array has been written successfully.
    with TemporaryDirectory(prefix=f".{root.name}-", dir=root.parent) as temporary:
        directory = Path(temporary)
        arrays = {
            name: np.lib.format.open_memmap(
                directory / f"{name}.npy",
                mode="w+",
                dtype=dtype,
                shape=(total_rows, spatial_size)
                if name in {"eta", "xi", "gxi"}
                else (total_rows,),
            )
            for name, dtype in {
                "eta": "float32",
                "xi": "float32",
                "gxi": "float32",
                "depth": "float64",
                "time": "float64",
                "frame_index": "int32",
                "simulation_id": "int64",
                "family_id": "int16",
                "parameter_group_id": f"U{group_width}",
                "dataset_split": "U10",
            }.items()
        }
        next_simulation_id = 0
        first_row = 0
        for path in batches:
            batch = load_completed_batch(path)
            if batch.shard is None:
                continue
            shard = batch.shard
            if shard["eta"].shape[1] != spatial_size:
                raise ValueError("all dataset batches must use the same spatial grid")
            row_count = len(shard["eta"])
            family = batch.family_id
            local_index = shard["simulation_local_index"]
            if trajectories is not None and family != PhysicalFamilyId.STOKES:
                rows, simulation_ids, row_splits = trajectories.assign(
                    family, first_row, local_index
                )
            else:
                rows = slice(first_row, first_row + row_count)
                accepted_indices, row_simulation = np.unique(
                    local_index, return_inverse=True
                )
                simulation_ids = next_simulation_id + row_simulation
                next_simulation_id += accepted_indices.size
                row_splits = splits[simulation_ids]
            for name in ("eta", "xi", "gxi", "depth", "time"):
                arrays[name][rows] = shard[name]
            arrays["frame_index"][rows] = shard["frame_index"]
            arrays["simulation_id"][rows] = simulation_ids
            arrays["family_id"][rows] = int(family)
            arrays["dataset_split"][rows] = row_splits
            arrays["parameter_group_id"][rows] = np.asarray(batch.parameter_group_ids)[
                local_index
            ]
            first_row += row_count
            del batch, shard
        for array in arrays.values():
            array.flush()
        np.save(
            directory / "x.npy", np.linspace(0.0, length, spatial_size, endpoint=False)
        )
        directory.rename(root)
    return root


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        action="append",
        required=True,
        help="Directory containing saved batch_*.npz files; repeat to combine directories.",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument(
        "--paper-layout",
        action="store_true",
        help="Reproduce the FB384 row order, simulation IDs and splits.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    args = parser.parse_args()
    batches = tuple(
        path
        for directory in args.input_root
        for path in directory.expanduser().resolve(strict=True).rglob("batch_*.npz")
    )
    print(
        build_dataset(
            args.output_root,
            batches,
            seed=args.seed,
            validation_fraction=args.validation_fraction,
            test_fraction=args.test_fraction,
            paper_layout=args.paper_layout,
        )
    )
