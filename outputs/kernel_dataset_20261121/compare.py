"""Stored fields of the kernel and JAX same-seed generations, matched by attempt.

    uv run --no-sync outputs/kernel_dataset_20261121/compare.py FAMILY
"""
import sys

import numpy as np

family = sys.argv[1]
D = "/home/johnma/dno-fno/outputs/kernel_dataset_20261121"

def load(path: str) -> dict[str, np.ndarray]:
    """Every batch of one generation, with simulation_local_index made unique across batches."""
    batches = [np.load(f"{D}/check_{path}_{family}/batches/{family}/batch_{index:06d}.npz") for index in range(2)]
    merged = {name: np.concatenate([batch[name] for batch in batches]) for name in ("eta", "xi", "gxi", "time", "depth",
                                                                              "frame_index")}
    merged["simulation_local_index"] = np.concatenate(
        [batch["simulation_local_index"] + 1000 * index for index, batch in enumerate(batches)])
    return merged


kernel, jax_path = load("kernel"), load("jax")
accepted = [set(np.unique(batch["simulation_local_index"]).tolist()) for batch in (kernel, jax_path)]
print(f"{family}: accepted kernel {len(accepted[0])}, JAX {len(accepted[1])}, both {len(accepted[0] & accepted[1])}; "
      f"only kernel {sorted(accepted[0] - accepted[1])}, only JAX {sorted(accepted[1] - accepted[0])}")
both = sorted(accepted[0] & accepted[1])
rows = [np.flatnonzero(np.isin(batch["simulation_local_index"], both)) for batch in (kernel, jax_path)]
for name in ("time", "depth", "frame_index"):
    assert np.array_equal(kernel[name][rows[0]], jax_path[name][rows[1]]), name
for name in ("eta", "xi", "gxi"):
    a, b = (batch[name][r].astype(np.float64) for batch, r in zip((jax_path, kernel), rows))
    error = np.linalg.norm(b - a, axis=-1) / np.linalg.norm(a, axis=-1)
    print(f"  {name}: per-frame relative difference median {np.median(error):.1e}, max {error.max():.1e}")
