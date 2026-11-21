"""Numerical settings for paper-dataset trajectory rollouts."""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, TypeAlias


TrajectoryFamily: TypeAlias = Literal[
    "tanaka",
    "benjamin_feir",
    "jonswap_tma",
]

RolloutNumerics = NamedTuple(
    "RolloutNumerics",
    [
        ("nx", int),
        ("target_nx", int),
        ("length", float),
        ("gravity", float),
        # Lower-cost approximation used repeatedly while advancing a rollout.
        ("integration_dno_order", int),
        # Re-evaluate saved states at higher accuracy instead of reusing the
        # lower-order DNO values computed while advancing the rollout.
        ("label_dno_order", int),
        ("pad_factor", int),
        ("maximum_wavenumber", float),
        ("target_maximum_wavenumber", float),
        ("saved_dt", float),
        ("substeps_per_saved_frame", int),
        ("gl2_residual_tolerance", float),
        ("gl2_iteration_cap", int),
        ("internal_hamiltonian_drift_threshold", float | None),
        # Integrate with the batched FP64 CUDA kernel (scripts/classical_batched; nx 1024, four fixed GL2 iterations).
        ("batched_kernel", bool),
    ],
)


_BASE_ROLLOUT_NUMERICS = RolloutNumerics(
    nx=1024,
    target_nx=1024,
    length=2.0 * math.pi,
    gravity=1.0,
    integration_dno_order=4,
    label_dno_order=6,
    pad_factor=8,
    maximum_wavenumber=256.0,
    target_maximum_wavenumber=128.0,
    saved_dt=0.08,
    substeps_per_saved_frame=8,
    gl2_residual_tolerance=1.0e-8,
    gl2_iteration_cap=4,
    internal_hamiltonian_drift_threshold=1.0e-3,
    batched_kernel=False,
)

# Every family integrates like the evaluation truth: M6 on 1024 points, |k| <= 128, batched kernel.
_KERNEL_ROLLOUT_NUMERICS = _BASE_ROLLOUT_NUMERICS._replace(
    integration_dno_order=6,
    maximum_wavenumber=128.0,
    # Labels at 2x padding reproduce 8x to float32 storage precision (3e-7 on 128 same-seed simulations, 2026-11-21).
    pad_factor=2,
    batched_kernel=True,
)

PAPER_ROLLOUT_NUMERICS: dict[TrajectoryFamily, RolloutNumerics] = {
    "tanaka": _KERNEL_ROLLOUT_NUMERICS._replace(internal_hamiltonian_drift_threshold=None),
    "benjamin_feir": _KERNEL_ROLLOUT_NUMERICS,
    "jonswap_tma": _KERNEL_ROLLOUT_NUMERICS,
}
