"""Check the displacement and shape errors used in the Tanaka figure."""

import numpy as np

from scripts.translation_alignment import aligned_fields, optimal_displacement, unwrap_displacements


def test_alignment_removes_only_translation() -> None:
    length = 2 * np.pi
    x = np.arange(128) * length / 128
    shifts = np.array([0.0, 0.05, -0.03, 0.28, -0.19])
    amplitudes = np.array([1.1, 1.0, 1.0, 0.9, 1.0])

    def surface(position: np.ndarray) -> np.ndarray:
        return np.cos(3 * position) + 0.3 * np.sin(7 * position) + 0.1 * np.cos(11 * position)

    truth = surface(x)
    prediction = amplitudes[:, None] * surface(x - shifts[:, None])
    fitted = np.array([optimal_displacement(row, truth, length) for row in prediction])
    np.testing.assert_allclose(fitted, shifts, rtol=0, atol=5e-9)
    aligned = aligned_fields(prediction, fitted, length)
    np.testing.assert_allclose(aligned, amplitudes[:, None] * truth, rtol=0, atol=3e-8)


def test_unwrap_restarts_after_nonfinite_frames() -> None:
    shifts = np.array([3.0, -3.0, np.nan, -3.0, 3.0])
    expected = [3.0, 2 * np.pi - 3.0, np.nan, -3.0, 3.0 - 2 * np.pi]
    np.testing.assert_allclose(unwrap_displacements(shifts, 2 * np.pi), expected)
