r"""Figure 12b-style score of trained surrogates: geometric mean over the same 32 cases per family of the final
surface error at T = 200 divided by M3's on that case, against single-rollout runtime, with Craig-Sulem M2-M5 and M3
(1x) dashed. The x coordinates are per-family medians of three warm Ada rollouts; the surrogates share the
3-epoch model's measured runtime on the 128-channel kernel because their inference architecture is the same.

    uv run --no-sync temp-paper-plots/one_epoch_sweep.py DIR=LABEL [DIR=LABEL ...]
    FIGURE="one-epoch-twoway-x2-sweep|One epoch, JONSWAP slope ≥ 0.04 dataset" \
        uv run --no-sync temp-paper-plots/one_epoch_sweep.py s004_c45=carbs_045 s004_c40=carbs_040 s004_c45_mb0=
    FIGURE="s004-best-model|Full-band training: 1, 3, 6 and 10 epochs vs one-epoch CARBS baselines" \
        uv run --no-sync temp-paper-plots/one_epoch_sweep.py \
        "s004_c45_had0_normuon_fb_d384_e10_f32=fb_d384, 10 epochs" \
        "s004_c45_had0_normuon_fb_d384_e6_f32=fb_d384, 6 epochs" \
        "s004_c45_had0_normuon_fb_d384_e3_f32=fb_d384, 3 epochs" \
        "s004_c45_had0_normuon_fb_d384_f32=fb_d384, 1 epoch" \
        carbs_057_f32=carbs_057 s004_c45_f32=carbs_045

FIGURE is "<file stem>|<title>": the figure lands in temp-paper-plots/<stem>.{png,pdf}. Labelled surrogates are listed
in argument order in every panel; an empty LABEL draws a small unlabelled gray dot (context runs such as ablations).

DIR is the surrogate's directory under outputs/test_panel_s004_32_T200, the 32 test-split cases per family of the
s004 dataset (JONSWAP slope s >= 0.04; e.g. s004_c45); surrogates not yet scored are skipped. JONSWAP's cases are
drawn in proportion to the test split's parameter groups (29 of 32 are two-way); the other families' are spread evenly over
their groups.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "outputs/test_panel_s004_32_T200"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"),
            ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP / TMA"))
ORDERS = (2, 3, 4, 5)
COLORS = ("#343b43", "#cf6327", "#008772", "#7855ad", "#007da6", "#ba3e75", "#9b761d", "#627b34", "#a4473b", "#4169a1",
          "#d1232a", "#2a9d2a")


def errors(path: Path, order: str) -> np.ndarray:
    return np.array(json.loads(path.read_text())["orders"][order]["terminal_eta_errors"], float)


def geomean_ratio(model: np.ndarray, m3: np.ndarray) -> float:
    return float(np.exp(np.nanmean(np.log(model / m3))))


STEM, TITLE = os.environ.get("FIGURE", "one-epoch-kernel-sweep|One epoch, kernel dataset").split("|")
scored_dirs = [(directory, label) for directory, label in (arg.split("=", 1) for arg in sys.argv[1:])
               if all((PANEL / directory / f"{family}.json").exists() for family, _ in FAMILIES)]
screens = [(directory, label, COLORS[i]) for i, (directory, label) in enumerate((d, lab) for d, lab in scored_dirs if lab)]
context = [directory for directory, label in scored_dirs if not label]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
    "xtick.color": "#59616a", "ytick.color": "#59616a",
})
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.08, hspace=0.32, wspace=0.22)
for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
    timing = json.loads((ROOT / f"outputs/ada_timing_T200_exact_w128/ada_{family}.json").read_text())
    seconds = {("model" if name.startswith("fourier") else name.split("_")[0]): float(np.median(record["seconds"]))
               for name, record in timing["families"][family]["methods"].items()}
    sweep = PANEL / f"classical/{family}.json"
    m3 = errors(sweep, "3")
    classical = {order: (seconds[f"M{order}"], geomean_ratio(errors(sweep, str(order)), m3)) for order in ORDERS}
    # The geomean skips blown-up cases, so a label names any it skipped.
    scored = [(geomean_ratio(model, m3), label if np.isfinite(model).all() else
               f"{label} ({np.isfinite(model).sum()}/{model.size} finite)", color)
              for directory, label, color in screens
              for model in [errors(PANEL / directory / f"{family}.json", "hero")]]
    background = [geomean_ratio(errors(PANEL / directory / f"{family}.json", "hero"), m3) for directory in context]
    ax.axhline(1, color="#899198", ls="--", lw=0.9, zorder=1)
    ax.plot(*np.asarray(list(classical.values())).T, "o-", color="#899198", markerfacecolor="white", ms=5, lw=1, zorder=2)
    for order, (x, y) in classical.items():
        ax.annotate(f"M{order}", (x, y), xytext=(-24, -4) if order == 2 else (7, 4), textcoords="offset points",
                    color="#667078", fontsize=10)
    ax.scatter(np.full(len(background), seconds["model"]), background, s=16, color="#bcc3c9", zorder=3)
    for row, (error, label, color) in enumerate(scored):
        # A wider diamond keeps the featured run visible even when a baseline dot lands on top.
        ax.scatter(seconds["model"], error, marker="D" if row == 0 else "o", s=90 if row == 0 else 46,
                   color=color, edgecolors="white", linewidths=0.6, zorder=5)
        ax.text(0.98, 0.95 - 0.065 * row, f"{label}  {error:.3f}× M3", transform=ax.transAxes,
                ha="right", va="top", color=color, fontsize=9.5,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    values = [y for _, y in classical.values()] + [error for error, _, _ in scored] + background
    log_low, log_high = np.log10([min(values), max(values)])
    span = log_high - log_low
    ax.set(yscale="log", xlim=(1.35, 1.1 * seconds["M5"]),
           ylim=(10**(log_low - 0.08 * span), 10**(log_high + 0.12 * span)))
    ax.yaxis.set_major_locator(LogLocator(numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", lw=0.6)
    ax.set_title(title, loc="left", fontsize=13, pad=10)
    ax.set_title(f"T = 200 · shared 3-epoch timing {seconds['model']:.3f} s", loc="right", fontsize=10, color="#777f86", pad=10)
    print(f"{family}: " + ", ".join(f"{label} {error:.3f}x" for error, label, _ in scored))
fig.suptitle(TITLE, x=0.08, y=0.965, ha="left", fontsize=18)
fig.text(0.08, 0.92, "RTX 6000 Ada · 32 test cases per family (29/32 JONSWAP two-way) · M2–M5 gray line, M3 dashed"
         + (" · gray dots: single-change ablations" if context else ""),
         color="#59616a", fontsize=10.5)
fig.supxlabel("Single-rollout runtime (seconds)", y=0.02, fontsize=12)
fig.supylabel("Final surface error vs M3, geometric mean over cases (× M3)", x=0.01, fontsize=12)
for extension in ("png", "pdf"):
    fig.savefig(ROOT / f"temp-paper-plots/{STEM}.{extension}", dpi=160, facecolor="white")
plt.close(fig)
