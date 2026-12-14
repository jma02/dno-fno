"""Run from the project root with uv run --no-sync final-paper-plots-chenliu/build.py."""

import os
import sys
from pathlib import Path

from pypdf import PdfWriter

os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from translation import translations  # noqa: E402
from comparisons import histories, mode_shares, runtime, steepness  # noqa: E402
from mode_balance import mode_balance_weights  # noqa: E402
from profiles import examples, snapshots  # noqa: E402
from style import FAMILIES, OUT  # noqa: E402


def gallery() -> None:
    pages = {
        "accuracy-vs-runtime": "Accuracy and runtime on RTX 6000 Ada",
        "accuracy-vs-runtime-h100": "Accuracy and runtime on H100",
        "error-vs-time": "Surface error over time",
        "hamiltonian-drift": "Hamiltonian drift",
        "jonswap-steepness": "JONSWAP/TMA steepness",
        "mode_share_growth": "Changes in Fourier mode shares",
        "mode-balance-weights-benjamin-feir": "Mode weights in a Benjamin–Feir run",
        "mode-balance-weights-two-way-sea": "Mode weights in a two-way sea",
        "tanaka_translation": "Translation of a Tanaka wave",
        "mlp_tangent_experiment": "MLP crest shift",
        "profiles/wave-profile-examples": "Wave families",
    }
    for suffix, group in (("-severe", "Severe"), ("", "Near-median error")):
        for name, family in FAMILIES:
            pages[f"profiles/profile-snapshots-{name.replace('_', '-')}{suffix}"] = f"{group} · {family}"
    with PdfWriter() as pdf:
        for stem, title in pages.items():
            pdf.append(OUT / f"{stem}.pdf", outline_item=title)
        pdf.write(OUT / "all-figures.pdf")


if __name__ == "__main__":
    runtime()
    histories()
    mode_shares()
    steepness()
    examples()
    snapshots(True)
    snapshots(False)
    translations()
    mode_balance_weights()
    gallery()
