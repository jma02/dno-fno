"""Gaussian humps released from rest in shallow water (the Cauchy--Poisson problem): a test-only family that never
enters training.

eta0 is a periodic Gaussian of amplitude A and width sigma with its mean removed, and xi0 = 0. The hump splits into two
counter-propagating halves, each of which fissions into solitary waves trailed by a dispersive tail; nonlinearity and
dispersion stay in balance, so the waves remain nonlinear to the end of the run. In finite and deep water the hump
instead spreads into a near-linear train that only tests linear dispersion, so those depths are left out. Depth and
amplitude over depth stay inside the trained ranges (Tanaka alpha 0.10-0.35, the Stokes and JONSWAP depths), so the
family is new in state structure only. sigma >= 0.06 keeps the initial spectrum below 2e-13 of its peak beyond the
solver's k = 128 filter.
"""

import numpy as np

DEPTH_BOUNDS = (0.03, 0.1)
WIDTH_TO_DEPTH_BOUNDS = (2.0, 5.0)
AMPLITUDE_TO_DEPTH_BOUNDS = (0.1, 0.3)


def sample_humps(n_ics: int, seed: int, nx: int,
                 length: float) -> tuple[list[dict[str, float | str]], np.ndarray, np.ndarray]:
    """Returns each case's parameters and the (n_ics, nx) eta and xi on x_j = j length / nx."""
    rng = np.random.default_rng(seed)
    cases: list[dict[str, float | str]] = []
    for _ in range(n_ics):
        depth = float(np.exp(rng.uniform(*np.log(DEPTH_BOUNDS))))
        cases.append({"group": "shallow", "depth": depth, "width": depth * float(rng.uniform(*WIDTH_TO_DEPTH_BOUNDS)),
                      "amplitude": depth * float(rng.uniform(*AMPLITUDE_TO_DEPTH_BOUNDS)),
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
