"""JONSWAP/TMA terminal error at T = 200 against single-rollout runtime, under the current sampling law and per-direction
slope laws s ~ U[low, high] up to the breaking edge, for the paper model (epoch 38) and Craig-Sulem orders M1-M5.

Same protocol as final-paper-plots/accuracy_vs_runtime.py: optimized lagged kernel, FP64 pad-8 M6 reference, RTX 6000 Ada
runtimes (fixed iteration counts, so the runtime does not depend on the sea). The first panel is the paper's 32 test
seas. The others pool the slope pilots (scripts/jonswap_slope_pilot.py: uniform draws of s per parameter group and slope
bin, kept if they pass the dataset's adjustment and production rejection rules), each sea weighted by one over the
pilots' combined draw density at its slope, so a panel is a uniform draw of s over the law's range with rejected draws
redrawn, as the dataset would build it. Medians and the share of seas where the model beats M3 are weighted; the
acceptance is the weighted share of draws that pass.

    uv run --no-sync temp-paper-plots/jonswap_slope_laws_runtime.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final-paper-plots"))
from style import AXIS, BLUE, INK_2, MUTED, TEXT_WIDTH, plt  # noqa: E402

ORDERS = range(1, 6)
# (archive, bin edges, seas per group and bin)
PILOTS = [(ROOT / "outputs/jonswap_slope_pilot_20261114_b", (0.02, 0.035, 0.05, 0.065, 0.075), 1),
          (ROOT / "outputs/jonswap_slope_pilot_steep_20261114", (0.065, 0.07, 0.075, 0.08), 2)]
LAWS = ((0.02, 0.065), (0.035, 0.065), (0.05, 0.065), (0.05, 0.075), (0.065, 0.08))
names = [*map(str, ORDERS), "hero"]
methods = json.loads((ROOT / "outputs/final_paper_timing_ada_T200_lag/ada_jonswap_tma.json").read_text())
seconds = {name.split("_")[0] if name.startswith("M") else "model": float(np.median(record["seconds"]))
           for name, record in methods["families"]["jonswap_tma"]["methods"].items()}


def percent(record: dict) -> np.ndarray:
    """Per-sea relative eta error at T = 200 in percent, non-finite runs as inf."""
    return 100 * np.asarray([np.inf if e is None else e for e in record["terminal_eta_errors"]])


def density(s: np.ndarray) -> np.ndarray:
    """Draws per group and unit slope, summed over the pilots."""
    total = np.zeros_like(s)
    for _, edges, per_bin in PILOTS:
        for low, high in zip(edges[:-1], edges[1:]):
            total += per_bin / (high - low) * ((s >= low) & (s < high))
    return total


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median of the weighted distribution; with equal weights and an even count, the mean of the middle two."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    middle = np.searchsorted(cumulative, 0.5 * cumulative[-1])
    if np.isclose(cumulative[middle], 0.5 * cumulative[-1]) and middle + 1 < values.size:
        return float(0.5 * (values[order][middle] + values[order][middle + 1]))
    return float(values[order][middle])


slope, drawn, accepted, errors = [], [], [], {name: [] for name in names}
for path, _, _ in PILOTS:
    with np.load(path / "jonswap_tma_trajs.npz") as saved:
        slope.append(saved["slope"])
        drawn.append(saved["drawn_slope"])
        accepted.append(saved["accepted"])
    record = json.loads((path / "eval/jonswap_tma.json").read_text())["orders"]
    for name in names:
        errors[name].append(percent(record[name]))
slope, drawn, accepted = map(np.concatenate, (slope, drawn, accepted))
errors = {name: np.concatenate(values) for name, values in errors.items()}
current = json.loads((ROOT / "outputs/final_paper_classical_kernel_T200_lag/jonswap_tma.json").read_text())["orders"]
panels = [(r"current law, $k_p H_s / 2 \leq 0.08$", {n: percent(current[n]) for n in names}, np.ones(32), None)]
for low, high in LAWS:
    members, draws = (slope >= low) & (slope < high), (drawn >= low) & (drawn < high)
    panels.append((rf"$s \sim U[{low}, {high}]$", {n: values[members] for n, values in errors.items()},
                   1 / density(slope[members]),
                   np.sum(accepted[draws] / density(drawn[draws])) / np.sum(1 / density(drawn[draws]))))

fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH, 5.0), sharey=True)
fig.subplots_adjust(left=0.085, right=0.99, top=0.9, bottom=0.09, hspace=0.32, wspace=0.08)
times = [seconds[f"M{m}"] for m in ORDERS]
lows, highs, labels = [], [], []
for ax, (title, panel, weights, acceptance) in zip(axes.flat, panels, strict=True):
    finite = {name: np.isfinite(values) for name, values in panel.items()}
    medians = [weighted_median(panel[str(m)][finite[str(m)]], weights[finite[str(m)]]) for m in ORDERS]
    model = weighted_median(panel["hero"][finite["hero"]], weights[finite["hero"]])
    beats = np.sum(weights * (panel["hero"] < panel["3"])) / np.sum(weights)
    seas = weights.size
    ax.axvline(seconds["M6"], color=AXIS, ls=":", lw=1, zorder=1)
    ax.plot(times, medians, color=MUTED, lw=1, zorder=2)
    ax.scatter(times, medians, s=22, color="white", edgecolors=MUTED, linewidths=1, zorder=3)
    row = [ax.annotate(f"$M = {m}$" + ("" if (n := int(finite[str(m)].sum())) == seas else f" ({n}/{seas})"),
                       (t, e), xytext=(5, 3), textcoords="offset points", color=INK_2, fontsize=7)
           for m, t, e in zip(ORDERS, times, medians, strict=True)]
    ax.scatter(seconds["model"], model, s=90, marker="*", color=BLUE, edgecolors="white", linewidths=0.6, zorder=5)
    labels.append((ax, row, (seconds["model"], model)))
    ax.text(0.03, 0.04, f"model {model:.2g}%, beats $M = 3$ on {100 * beats:.0f}%\n{seas} seas"
            + ("" if acceptance is None else f", {100 * acceptance:.0f}% of draws kept"),
            transform=ax.transAxes, ha="left", va="bottom", color=INK_2, fontsize=7)
    ax.set_title(title, loc="left", pad=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.8, 3.8)
    lows.append(min(*medians, model))
    highs.append(max(medians))
axes[0, 0].set_ylim(min(lows) / 40, max(highs) * 6)
fig.supylabel(r"median error of $\eta$ at $T = 200$ (%)", fontsize=8.5, x=0.012)
fig.supxlabel("runtime of one simulation to $T = 200$ (s)", fontsize=8.5, y=0.01)
fig.legend(handles=[
    Line2D([], [], color=MUTED, lw=1, marker="o", mfc="white", mec=MUTED, ms=4.5, label="Craig–Sulem series, order $M$"),
    Line2D([], [], color=BLUE, marker="*", ls="none", ms=9, mec="white", mew=0.6, label=r"learned surrogate $G_\theta$ (epoch 38)"),
    Line2D([], [], color=AXIS, ls=":", lw=1, label="reference solver ($M = 6$)"),
], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.canvas.draw()


def marker_box(ax: plt.Axes, point: tuple[float, float], radius: float) -> Bbox:
    """Square of half-width radius (points) around a data point, in display coordinates."""
    x, y = ax.transData.transform(point)
    r = radius * fig.dpi / 72
    return Bbox.from_extents(x - r, y - r, x + r, y + r)


# As in final-paper-plots/accuracy_vs_runtime.py: an order label that collides with the next one, with the star or with
# the reference line goes below left of its point.
for ax, row, star in labels:
    for label, following in zip(row, row[1:]):
        if label.get_window_extent().overlaps(following.get_window_extent()):
            label.xyann = (-5, -3)
            label.set(ha="right", va="top")
    reference = ax.transData.transform((seconds["M6"], 1))[0]
    for label in row:
        if label.get_window_extent().overlaps(marker_box(ax, star, 5)) or label.get_window_extent().x1 > reference:
            label.xyann = (-5, -3)
            label.set(ha="right", va="top")
out = Path(__file__).resolve().parent / "jonswap-slope-laws-runtime"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
