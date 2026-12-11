"""Gaussian humps released from rest (the Cauchy--Poisson problem): a test-only family that never enters training.

eta0 is a periodic Gaussian of amplitude A and width sigma with its mean removed, and xi0 = 0. The hump splits into two
counter-propagating halves that disperse into chirped trains; in shallow water each half also fissions into solitary
waves. Depth, amplitude over depth and slope stay inside the trained ranges (Tanaka alpha 0.10-0.35, the Stokes and
JONSWAP depths), so the family is new in state structure only. sigma >= 0.06 keeps the initial spectrum below 2e-13 of
its peak beyond the solver's k = 128 filter.
"""

import numpy as np

HUMP_PARAMETER_GROUPS = ("shallow", "finite", "deep")
SHALLOW_DEPTH_BOUNDS = (0.03, 0.1)
SHALLOW_WIDTH_TO_DEPTH_BOUNDS = (2.0, 5.0)
SHALLOW_AMPLITUDE_TO_DEPTH_BOUNDS = (0.1, 0.3)
WIDTH_BOUNDS = (0.06, 0.4)
FINITE_DEPTH_TO_WIDTH_BOUNDS = (0.7, 3.0)
DEEP_DEPTH_BOUNDS = (5.0, 25.0)
MAXIMUM_SLOPE_BOUNDS = (0.04, 0.15)  # A exp(-1/2) / sigma, the Gaussian's steepest slope


def sample_humps(n_ics: int, seed: int, nx: int,
                 length: float) -> tuple[list[dict[str, float | str]], np.ndarray, np.ndarray]:
    """Case i belongs to group i mod 3. Returns each case's parameters and the (n_ics, nx) eta and xi on
    x_j = j length / nx."""
    rng = np.random.default_rng(seed)
    cases: list[dict[str, float | str]] = []
    for index in range(n_ics):
        group = HUMP_PARAMETER_GROUPS[index % len(HUMP_PARAMETER_GROUPS)]
        if group == "shallow":
            depth = float(np.exp(rng.uniform(*np.log(SHALLOW_DEPTH_BOUNDS))))
            width = depth * float(rng.uniform(*SHALLOW_WIDTH_TO_DEPTH_BOUNDS))
            amplitude = depth * float(rng.uniform(*SHALLOW_AMPLITUDE_TO_DEPTH_BOUNDS))
        else:
            width = float(np.exp(rng.uniform(*np.log(WIDTH_BOUNDS))))
            depth = (width * float(rng.uniform(*FINITE_DEPTH_TO_WIDTH_BOUNDS)) if group == "finite"
                     else float(rng.uniform(*DEEP_DEPTH_BOUNDS)))
            amplitude = float(rng.uniform(*MAXIMUM_SLOPE_BOUNDS)) * width * float(np.exp(0.5))
        cases.append({"group": group, "depth": depth, "width": width, "amplitude": amplitude,
                      "center": float(rng.uniform(0.0, length))})
    widths, centers, amplitudes = (np.asarray([case[name] for case in cases], dtype=np.float64)[:, None]
                                   for name in ("width", "center", "amplitude"))
    # Poisson summation: the periodized Gaussian is sigma sqrt(2 pi) / L * sum_k exp(-(k sigma)^2 / 2 - i k x0) e^{ikx};
    # dropping k = 0 removes its mean.
    wavenumbers = 2.0 * np.pi * np.fft.rfftfreq(nx, length / nx)
    spectra = np.exp(-0.5 * (wavenumbers * widths) ** 2 - 1j * wavenumbers * centers)
    spectra[:, 0] = 0.0
    return cases, amplitudes * widths * np.sqrt(2.0 * np.pi) / length * nx * np.fft.irfft(spectra, nx), np.zeros(
        (n_ics, nx))
