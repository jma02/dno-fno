"""Figure 12b-style score of trained surrogates: geometric mean over the same 32 cases per family of the final
surface error at T = 200 divided by M3's on that case, against single-rollout runtime, with Craig-Sulem M2-M5 and M3
(1x) dashed. Every surrogate shares the model's runtime; its multiple of M3 is listed per panel, best first.

    uv run --no-sync temp-paper-plots/one_epoch_sweep.py DIR=LABEL [DIR=LABEL ...]
    FIGURE="one-epoch-twoway-x2-sweep|One epoch, two-way x2 dataset" uv run --no-sync temp-paper-plots/one_epoch_sweep.py ...

FIGURE is "<file stem>|<title>": the figure lands in temp-paper-plots/<stem>.{png,pdf}.

DIR is the surrogate's directory under outputs/test_panel_x2_32_T200, the 32 test-split cases per family of the x2
dataset (e.g. carbs_045); surrogates not yet scored are skipped. JONSWAP's cases are weighted by their parameter
groups' shares of the test split (89% two-way), since the panel itself is even over groups.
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
PANEL = ROOT / "outputs/test_panel_x2_32_T200"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"),
            ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP / TMA"))
ORDERS = (2, 3, 4, 5)
COLORS = ("#343b43", "#cf6327", "#008772", "#7855ad", "#007da6", "#ba3e75", "#9b761d", "#627b34", "#a4473b", "#4169a1")


def errors(path: Path, order: str) -> np.ndarray:
    return np.array(json.loads(path.read_text())["orders"][order]["terminal_eta_errors"], float)


def geomean_ratio(model: np.ndarray, m3: np.ndarray, weight: np.ndarray) -> float:
    log_ratio = np.log(model / m3)
    finite = np.isfinite(log_ratio)
    return float(np.exp(np.sum(weight[finite] * log_ratio[finite]) / np.sum(weight[finite])))


STEM, TITLE = os.environ.get("FIGURE", "one-epoch-kernel-sweep|One epoch, kernel dataset").split("|")
screens = [(directory, label, COLORS[i % len(COLORS)])
           for i, (directory, label) in enumerate(arg.split("=", 1) for arg in sys.argv[1:])
           if all((PANEL / directory / f"{family}.json").exists() for family, _ in FAMILIES)]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
    "xtick.color": "#59616a", "ytick.color": "#59616a",
})
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.08, hspace=0.32, wspace=0.22)
for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
    timing = json.loads((ROOT / f"outputs/final_paper_timing_ada_T200_lag/ada_{family}.json").read_text())
    seconds = {("model" if name.startswith("fourier") else name.split("_")[0]): float(np.median(record["seconds"]))
               for name, record in timing["families"][family]["methods"].items()}
    sweep = PANEL / f"classical/{family}.json"
    m3 = errors(sweep, "3")
    weight = np.ones(m3.size)
    if family == "jonswap_tma":
        # Weighted like the test split (89% two-way): each case stands for its parameter group's share of the split,
        # split among that group's cases on the panel, which is even over groups.
        source = json.loads((PANEL / "jonswap_tma_summary.json").read_text())["evaluation_source"]
        arrays = {name: np.load(Path(source["dataset"]) / f"{name}.npy", mmap_mode="r")
                  for name in ("family_id", "dataset_split", "frame_index", "parameter_group_id")}
        split_groups = arrays["parameter_group_id"][np.flatnonzero(
            (arrays["family_id"] == source["family_id"]) & (arrays["dataset_split"] == "test")
            & (arrays["frame_index"] == 0))]
        groups = np.asarray(source["selected_parameter_group_ids"])
        weight = np.array([np.mean(split_groups == group) / np.sum(groups == group) for group in groups])
    classical = {order: (seconds[f"M{order}"], geomean_ratio(errors(sweep, str(order)), m3, weight))
                 for order in ORDERS}
    # The geomean skips blown-up cases, so a label names any it skipped.
    scored = sorted(((geomean_ratio(model, m3, weight), label if np.isfinite(model).all() else
                      f"{label} ({np.isfinite(model).sum()}/{model.size} finite)", color)
                     for directory, label, color in screens
                     for model in [errors(PANEL / directory / f"{family}.json", "hero")]), key=lambda item: item[0])
    ax.axhline(1, color="#899198", ls="--", lw=0.9, zorder=1)
    ax.plot(*np.asarray(list(classical.values())).T, "o-", color="#899198", markerfacecolor="white", ms=5, lw=1, zorder=2)
    for order, (x, y) in classical.items():
        ax.annotate(f"M{order}", (x, y), xytext=(-24, -4) if order == 2 else (7, 4), textcoords="offset points",
                    color="#667078", fontsize=10)
    for row, (error, label, color) in enumerate(scored):
        ax.scatter(seconds["model"], error, s=46, color=color, edgecolors="white", linewidths=0.6, zorder=5)
        ax.text(0.98, 0.95 - 0.055 * row, f"{label}  {error:.2f}× M3", transform=ax.transAxes,
                ha="right", va="top", color=color, fontsize=9)
    values = [y for _, y in classical.values()] + [error for error, _, _ in scored]
    log_low, log_high = np.log10([min(values), max(values)])
    span = log_high - log_low
    ax.set(yscale="log", xlim=(1.35, 1.1 * seconds["M5"]),
           ylim=(10**(log_low - 0.1 * span), 10**(log_high + (0.1 + 0.08 * len(scored)) * span)))
    ax.yaxis.set_major_locator(LogLocator(numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", lw=0.6)
    ax.set_title(title, loc="left", fontsize=13, pad=10)
    ax.set_title("T = 200", loc="right", fontsize=10, color="#777f86", pad=10)
    print(f"{family}: " + ", ".join(f"{label} {error:.2f}x" for error, label, _ in scored))
fig.suptitle(TITLE, x=0.08, y=0.965, ha="left", fontsize=18)
fig.text(0.08, 0.92, "RTX 6000 Ada · 32 x2 test-split cases per family, JONSWAP weighted like the dataset (89% two-way)"
         " · weight EMA · classical M2–M5 (gray), M3 dashed", color="#59616a", fontsize=10.5)
fig.supxlabel("Single-rollout runtime (seconds)", y=0.02, fontsize=12)
fig.supylabel("Final surface error vs M3, geometric mean over cases (× M3)", x=0.01, fontsize=12)
for extension in ("png", "pdf"):
    fig.savefig(ROOT / f"temp-paper-plots/{STEM}.{extension}", dpi=160, facecolor="white")
plt.close(fig)
