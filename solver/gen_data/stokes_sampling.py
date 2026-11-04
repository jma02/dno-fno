"""Parameter sampling for the paper-dataset fifth-order Stokes family.

The four parameter groups cross finite- and deep-water branches with moderate
(0.03-0.15) and steep (0.15-0.25) carrier-steepness intervals. Amplitude is also
capped where the M6 truth stays clean to T=200 (2026-11-04 audit): a <= 0.04 in
deep water, where larger amplitudes at low carrier modes blow up within t=20,
and a/h <= 0.2 at finite depth, where a/h >= 0.24 grows grid-scale ringing.
Finite-depth amplitudes are redrawn in their interval until the conservative
fifth-order support condition ``Ur_+ <= 26`` holds.
"""

from __future__ import annotations

import math
from typing import Literal, NamedTuple, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np

from solver.reference_solutions.stokes_wave import (
    FINITE_DEPTH_STOKES_URSELL_LIMIT,
    finite_depth_stokes_ursell_upper_bound,
)
from solver.gen_data.pipeline.types import PhysicalFamilyId


StokesBranch: TypeAlias = Literal["finite", "deep"]
PAPER_GRAVITY = 1.0
PAPER_DOMAIN_LENGTH = 2.0 * np.pi
PAPER_AMPLITUDE_MINIMUM = 0.000766
DEEP_AMPLITUDE_MAXIMUM = 0.04
FINITE_AMPLITUDE_DEPTH_RATIO_MAXIMUM = 0.2
FINITE_DEPTH_BOUNDS = (0.02, 1.5)
DEEP_DEPTH_BOUNDS = (4.0, 50.0)
FINITE_DEPTH_WAVENUMBER_BOUNDS = (0.5, 5.0)
DEEP_DEPTH_WAVENUMBER_MINIMUM = 5.0
MAXIMUM_URSELL_REDRAWS = 1000

_FINITE_CARRIER_MODES = tuple(range(14, 27))
_DEEP_CARRIER_MODES = tuple(range(3, 21))
STOKES_PARAMETER_GROUPS: dict[
    str, tuple[StokesBranch, tuple[float, float], tuple[int, ...]]
] = {
    "finite_moderate": ("finite", (0.03, 0.15), _FINITE_CARRIER_MODES),
    "finite_steep": ("finite", (0.15, 0.25), _FINITE_CARRIER_MODES),
    "deep_moderate": ("deep", (0.03, 0.15), _DEEP_CARRIER_MODES),
    "deep_steep": ("deep", (0.15, 0.25), tuple(range(6, 21))),  # a <= 0.04 leaves k < 6 almost no steep interval
}

_compiled_finite_depth_ursell = jax.jit(finite_depth_stokes_ursell_upper_bound)


StokesSample = NamedTuple(
    "StokesSample",
    [
        ("branch", StokesBranch),
        ("carrier_mode", int),
        ("depth", float),
        ("phase", float),
        ("amplitude", float),
    ],
)


def sample_stokes_simulation(
    parameter_group_id: str,
    *,
    seed: int,
    attempt_number: int,
) -> StokesSample | None:
    """Sample one Stokes state, or return ``None`` if amplitude redraws expire."""

    branch, steepness_bounds, carrier_modes = STOKES_PARAMETER_GROUPS[
        parameter_group_id
    ]

    rng = np.random.Generator(
        np.random.PCG64((seed, PhysicalFamilyId.STOKES, attempt_number))
    )
    carrier_mode = carrier_modes[int(rng.integers(0, len(carrier_modes)))]
    wavenumber = 2.0 * math.pi * carrier_mode / PAPER_DOMAIN_LENGTH
    if branch == "finite":
        depth_lower = max(
            FINITE_DEPTH_BOUNDS[0],
            FINITE_DEPTH_WAVENUMBER_BOUNDS[0] / wavenumber,
        )
        depth_upper = min(
            FINITE_DEPTH_BOUNDS[1],
            FINITE_DEPTH_WAVENUMBER_BOUNDS[1] / wavenumber,
        )
    else:
        depth_lower = max(
            DEEP_DEPTH_BOUNDS[0],
            DEEP_DEPTH_WAVENUMBER_MINIMUM / wavenumber,
        )
        depth_upper = DEEP_DEPTH_BOUNDS[1]
    depth = (
        depth_lower
        if depth_lower == depth_upper
        else float(np.exp(rng.uniform(np.log(depth_lower), np.log(depth_upper))))
    )
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    amplitude_lower = max(PAPER_AMPLITUDE_MINIMUM, steepness_bounds[0] / wavenumber)
    amplitude_upper = min(steepness_bounds[1] / wavenumber,
                          DEEP_AMPLITUDE_MAXIMUM if branch == "deep" else FINITE_AMPLITUDE_DEPTH_RATIO_MAXIMUM * depth)
    if amplitude_lower >= amplitude_upper:  # finite depth too shallow for this steepness interval
        return None

    # All redraws come from one vector of the same stream, so the accepted amplitude matches drawing them one by one.
    amplitudes = rng.uniform(amplitude_lower, amplitude_upper, size=1 if branch == "deep" else MAXIMUM_URSELL_REDRAWS + 1)
    if branch == "deep":
        return StokesSample(branch, carrier_mode, depth, phase, float(amplitudes[0]))
    with jax.enable_x64():
        ursell = np.asarray(jax.device_get(_compiled_finite_depth_ursell(
            jnp.asarray(wavenumber, dtype=jnp.float64),
            jnp.asarray(depth, dtype=jnp.float64),
            jnp.asarray(PAPER_GRAVITY, dtype=jnp.float64),
            jnp.asarray(amplitudes, dtype=jnp.float64),
        )), dtype=np.float64)
    valid = np.flatnonzero(np.isfinite(ursell) & (ursell <= FINITE_DEPTH_STOKES_URSELL_LIMIT))
    return StokesSample(branch, carrier_mode, depth, phase, float(amplitudes[valid[0]])) if valid.size else None
