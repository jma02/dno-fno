"""Focused wave groups (NewWave, Tromans, Anaturk and Hagemeijer 1991): a test-only rogue-wave family that never
enters training.

Parameters follow the one-way JONSWAP/TMA training law (spectrum, peak enhancement, peak wavenumber, depth,
significant slope s of the initial sea, relative height); the phases and amplitude weights differ. The linear
components a_n = A E_n (E_n the spectrum's energy fractions) all crest together at (x_f, t_f) mid-run:
eta = A sum_n E_n cos(k_n (x - x_f) - omega_n (t - t_f)), with A set by s. A draw is kept only if its focused crest
reaches the rogue-wave criterion A >= 1.25 H_s (Dysthe, Krogstad and Mueller 2008).
"""

import numpy as np

from solver.gen_data.jonswap_tma import (PAPER_PEAK_ENHANCEMENTS, PAPER_RESOLVED_BAND_MAXIMUM_WAVENUMBER,
                                         JonswapTmaParameters, ResolvedBand, finite_depth_angular_frequency,
                                         jonswap_tma_spectrum)
from solver.gen_data.jonswap_tma_sampling import (DEEP_DEPTH_BOUNDS, FINITE_DEPTH_BOUNDS, PEAK_WAVENUMBER_BOUNDS,
                                                  RELATIVE_HEIGHT_MAXIMUM, SLOPE_BOUNDS)

FOCUSED_PARAMETER_GROUPS = ("finite", "deep")
ROGUE_CREST_OVER_HS = 1.25
FOCUS_TIME_BOUNDS = (40.0, 120.0)


def sample_focused_groups(n_ics: int, seed: int, nx: int,
                          length: float) -> tuple[list[dict[str, float | str]], np.ndarray, np.ndarray]:
    """Case i belongs to group i mod 2. Returns each case's parameters and the (n_ics, nx) eta and xi on
    x_j = j length / nx."""
    rng = np.random.default_rng(seed)
    band = ResolvedBand(length=length, maximum_wavenumber=PAPER_RESOLVED_BAND_MAXIMUM_WAVENUMBER)
    x = length * np.arange(nx) / nx
    cases: list[dict[str, float | str]] = []
    etas, xis = [], []
    for index in range(n_ics):
        group = FOCUSED_PARAMETER_GROUPS[index % len(FOCUSED_PARAMETER_GROUPS)]
        while True:
            peak = float(rng.uniform(*PEAK_WAVENUMBER_BOUNDS))
            depth = float(rng.uniform(*(FINITE_DEPTH_BOUNDS if group == "finite" else DEEP_DEPTH_BOUNDS)))
            enhancement = float(rng.choice(PAPER_PEAK_ENHANCEMENTS))
            slope = float(rng.uniform(*SLOPE_BOUNDS))
            spectrum = jonswap_tma_spectrum(
                JonswapTmaParameters(depth=depth, significant_height=1.0, peak_wavenumber=peak,
                                     peak_enhancement=enhancement, right_moving_fraction=1.0), band=band)
            # With a_n = A E_n the initial sea's own spectrum is E^2: its standard deviation is A sqrt(sum E^2 / 2) and
            # its significant slope (H_s k_rms / 4, the training law's measure) A sqrt(sum E^2 k^2 / 2).
            amplitude = slope / float(np.sqrt(np.sum((spectrum.energy_fractions * spectrum.wavenumbers) ** 2) / 2.0))
            significant_height = 4.0 * amplitude * float(np.sqrt(np.sum(spectrum.energy_fractions**2) / 2.0))
            if (amplitude >= ROGUE_CREST_OVER_HS * significant_height
                    and significant_height / (2.0 * depth) <= RELATIVE_HEIGHT_MAXIMUM):
                break
        focus_x, focus_t = float(rng.uniform(0.0, length)), float(rng.uniform(*FOCUS_TIME_BOUNDS))
        omega = finite_depth_angular_frequency(spectrum.wavenumbers, depth=depth, gravity=1.0)
        components = amplitude * spectrum.energy_fractions
        phase = spectrum.wavenumbers[:, None] * (x[None, :] - focus_x) + (omega * focus_t)[:, None]
        etas.append(components @ np.cos(phase))
        xis.append((components / omega) @ np.sin(phase))  # g / omega_n times each right-moving component
        cases.append({"group": group, "depth": depth, "peak_wavenumber": peak, "peak_enhancement": enhancement,
                      "initial_slope": slope, "amplitude": amplitude, "crest_over_hs": amplitude / significant_height,
                      "focus_x": focus_x, "focus_t": focus_t})
    return cases, np.stack(etas), np.stack(xis)
