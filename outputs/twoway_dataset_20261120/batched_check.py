"""Batched-kernel Tanaka generation against the pad-8 JAX generation of the same 128 seeded simulations (main_m2_q1).

    uv run --no-sync outputs/twoway_dataset_20261120/batched_check.py
"""
import numpy as np

T = "/home/johnma/dno-fno/outputs/twoway_dataset_20261120"
reference = np.load(f"{T}/timing_tanaka/batches/tanaka/batch_000000.npz")
batched = np.load(f"{T}/batched_tanaka/batches/tanaka/batch_000000.npz")
for name in ("time", "depth", "simulation_local_index", "parameter_group_id"):
    assert np.array_equal(reference[name], batched[name]), name
for name in ("eta", "xi", "gxi"):
    a, b = reference[name].astype(np.float64), batched[name].astype(np.float64)
    error = np.linalg.norm(b - a, axis=-1) / np.linalg.norm(a, axis=-1)
    print(f"{name}: per-frame relative difference median {np.median(error):.1e}, max {error.max():.1e}")
