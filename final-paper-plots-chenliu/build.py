"""Run from the project root with uv run --no-sync final-paper-plots-chenliu/build.py."""

import os
import sys
from pathlib import Path

from pypdf import PdfWriter

os.environ["JAX_PLATFORMS"] = "cpu"
sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from translation import translations  # noqa: E402
from comparisons import held_out_runtime, histories, runtime  # noqa: E402
from mode_balance import mode_balance_weights  # noqa: E402
from profiles import examples, held_out_snapshots, snapshots  # noqa: E402
from steepness import render as steepness  # noqa: E402
from style import FAMILIES, OUT  # noqa: E402


def gallery() -> None:
    pages = {
        "accuracy-vs-runtime-1024": "Accuracy and runtime on RTX 6000 Ada",
        "accuracy-vs-runtime-ood": "Focused waves and shallow-water humps · Accuracy and runtime",
        "error-vs-time": "Surface error over time",
        "hamiltonian-drift": "Hamiltonian drift",
        "steepness-vs-M3": "Steepness · Surrogate error relative to M3",
        "error-vs-steepness": "Steepness · Surface error",
        "mode-balance-weights-benjamin-feir": "Mode weights in a Benjamin–Feir run",
        "mode-balance-weights-two-way-sea": "Mode weights in a two-way sea",
        "tanaka_translation": "Translation of a Tanaka wave",
        "profiles/wave-profile-examples": "Wave families",
        "profiles/focused-profiles-finite": "Focused wave group · Finite depth",
        "profiles/focused-profiles-deep": "Focused wave group · Deep water",
        "profiles/hump-profiles-shallow": "Gaussian hump · Shallow water",
        "profiles/four-families": "Four wave families at initial, event and final times",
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
    held_out_runtime()
    histories()
    steepness()
    examples()
    snapshots(True)
    snapshots(False)
    held_out_snapshots()
    translations()
    mode_balance_weights()
    gallery()
