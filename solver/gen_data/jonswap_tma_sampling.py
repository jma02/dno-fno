"""Parameter sampling for the paper-dataset JONSWAP/TMA family.

The 27 parameter groups are the Cartesian product of three depth regimes,
three peak-enhancement values, and three right-moving energy fractions.
Every group draws the per-direction RMS slope
s = (H_s / 4) sqrt(sum_k f_k k^2) sqrt(max(r, 1 - r)) uniformly from
SLOPE_BOUNDS and solves H_s from it; k_p and h follow the group's depth regime
and are redrawn at fixed s until H_s / (2h) <= RELATIVE_HEIGHT_MAXIMUM and the
spectrum fits the band.
"""

from __future__ import annotations

from typing import Literal, NamedTuple, TypeAlias

import numpy as np
from numpy.typing import NDArray

from solver.gen_data.jonswap_tma import (
    PAPER_PEAK_ENHANCEMENTS,
    PAPER_RELATIVE_FREQUENCY_MAXIMUM,
    PAPER_RIGHT_MOVING_FRACTIONS,
    PAPER_SHALLOW_PEAK_MODES,
    JonswapTmaParameters,
    ResolvedBand,
    finite_depth_angular_frequency,
    jonswap_tma_spectrum,
    positive_mode_wavenumbers,
)
from solver.gen_data.pipeline.types import PhysicalFamilyId


FloatArray: TypeAlias = NDArray[np.float64]
DepthRegime: TypeAlias = Literal["shallow", "finite", "deep"]

PEAK_WAVENUMBER_BOUNDS = (2.0, 12.0)
FINITE_DEPTH_BOUNDS = (0.1, 1.5)
DEEP_DEPTH_BOUNDS = (5.0, 25.0)
SHALLOW_DEPTH_WAVENUMBER_BOUNDS = (0.2, 1.5)
# Lower end: below s = 0.04 M3 is nearly exact (two-way T = 200 error ~ s^4-5), so those seas test nothing a surrogate
# adds (12-02: carbs_045 loses to M3 only there). Upper end: where the dataset's adjustment and production rejection
# starts on two-way seas (93% kept at 0.055-0.06, 81% at 0.06-0.065).
SLOPE_BOUNDS = (0.04, 0.06)
RELATIVE_HEIGHT_MAXIMUM = 0.16


JONSWAP_TMA_PARAMETER_GROUPS: dict[str, tuple[DepthRegime, float, float]] = {
    (
        f"{depth_regime}__gamma_{format(peak_enhancement, 'g').replace('.', 'p')}"
        f"__right_{format(right_moving_fraction, 'g').replace('.', 'p')}"
    ): (depth_regime, peak_enhancement, right_moving_fraction)
    for depth_regime in ("shallow", "finite", "deep")
    for peak_enhancement in PAPER_PEAK_ENHANCEMENTS
    for right_moving_fraction in PAPER_RIGHT_MOVING_FRACTIONS
}


JonswapTmaSample = NamedTuple(
    "JonswapTmaSample",
    [
        ("parameters", JonswapTmaParameters),
        ("phase_right", FloatArray),
        ("phase_left", FloatArray),
    ],
)


def sample_jonswap_tma_simulation(
    parameter_group_id: str,
    *,
    seed: int,
    attempt_number: int,
    band: ResolvedBand,
) -> JonswapTmaSample:
    """Sample parameters and both phase arrays from one JONSWAP/TMA group."""

    rng = np.random.Generator(
        np.random.PCG64((seed, PhysicalFamilyId.JONSWAP_TMA, attempt_number))
    )
    return sample_jonswap_tma_at_slope(
        parameter_group_id, float(rng.uniform(*SLOPE_BOUNDS)), rng=rng, band=band
    )


def sample_jonswap_tma_at_slope(
    parameter_group_id: str,
    slope: float,
    *,
    rng: np.random.Generator,
    band: ResolvedBand,
) -> JonswapTmaSample:
    """Redraw peak and depth at a fixed slope until the sea fits the band."""
    depth_regime, peak_enhancement, right_moving_fraction = JONSWAP_TMA_PARAMETER_GROUPS[
        parameter_group_id
    ]
    depth_bounds = FINITE_DEPTH_BOUNDS if depth_regime == "finite" else DEEP_DEPTH_BOUNDS
    while True:
        if depth_regime == "shallow":
            peak_wavenumber = (
                2.0 * np.pi * int(rng.choice(PAPER_SHALLOW_PEAK_MODES)) / band.length
            )
            depth = float(rng.uniform(*SHALLOW_DEPTH_WAVENUMBER_BOUNDS)) / peak_wavenumber
        else:
            peak_wavenumber = float(rng.uniform(*PEAK_WAVENUMBER_BOUNDS))
            depth = float(rng.uniform(*depth_bounds))
        spectrum = jonswap_tma_spectrum(
            JonswapTmaParameters(
                depth=depth,
                significant_height=1.0,
                peak_wavenumber=peak_wavenumber,
                peak_enhancement=peak_enhancement,
                right_moving_fraction=right_moving_fraction,
            ),
            band=band,
        )
        significant_height = 4.0 * slope / float(
            np.sqrt(np.sum(spectrum.energy_fractions * spectrum.wavenumbers**2))
            * np.sqrt(max(right_moving_fraction, 1.0 - right_moving_fraction))
        )
        frequencies = finite_depth_angular_frequency(
            np.asarray([peak_wavenumber, band.maximum_wavenumber]),
            depth=depth,
            gravity=1.0,
        )
        if (
            significant_height / (2.0 * depth) <= RELATIVE_HEIGHT_MAXIMUM
            and frequencies[1] >= PAPER_RELATIVE_FREQUENCY_MAXIMUM * frequencies[0]
        ):
            break
    number_of_modes = positive_mode_wavenumbers(band=band).size
    return JonswapTmaSample(
        JonswapTmaParameters(
            depth=depth,
            significant_height=significant_height,
            peak_wavenumber=peak_wavenumber,
            peak_enhancement=peak_enhancement,
            right_moving_fraction=right_moving_fraction,
        ),
        rng.uniform(0.0, 2.0 * np.pi, size=number_of_modes),
        rng.uniform(0.0, 2.0 * np.pi, size=number_of_modes),
    )
