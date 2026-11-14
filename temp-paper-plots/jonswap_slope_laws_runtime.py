"""JONSWAP/TMA terminal error at T = 200 against single-rollout runtime, under the current sampling law and the proposed
per-direction slope laws, for the paper model (epoch 38) and Craig-Sulem orders M1-M5.

Same protocol as final-paper-plots/accuracy_vs_runtime.py: optimized lagged kernel, FP64 pad-8 M6 reference, RTX 6000 Ada
runtimes (fixed iteration counts, so the runtime does not depend on the sea). Left: the paper's 32 test seas. Middle and
right: the slope pilot (scripts/jonswap_slope_pilot.py, one sea per parameter group and slope bin, bins of equal width
0.015), pooled over the bins that make up each law. Seas the adjustment rejected are absent, as a redraw replaces them.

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
PILOT = ROOT / "outputs/jonswap_slope_pilot_20261114"
methods = json.loads((ROOT / "outputs/final_paper_timing_ada_T200_lag/ada_jonswap_tma.json").read_text())
seconds = {name.split("_")[0] if name.startswith("M") else "model": float(np.median(record["seconds"]))
           for name, record in methods["families"]["jonswap_tma"]["methods"].items()}
names = [*map(str, ORDERS), "hero"]


def percent(record: dict) -> np.ndarray:
    """Per-sea relative eta error at T = 200 in percent, non-finite runs as inf."""
    return 100 * np.asarray([np.inf if e is None else e for e in record["terminal_eta_errors"]])


current = json.loads((ROOT / "outputs/final_paper_classical_kernel_T200_lag/jonswap_tma.json").read_text())["orders"]
pilot = json.loads((PILOT / "eval/jonswap_tma.json").read_text())["orders"]
with np.load(PILOT / "jonswap_tma_trajs.npz") as saved:
    slope = saved["slope"]
panels = [(r"current law, $k_p H_s / 2 \leq 0.08$", {n: percent(current[n]) for n in names})]
for low in (0.02, 0.035):
    members = (slope >= low) & (slope < 0.065)
    panels.append((rf"$s \sim U[{low}, 0.065]$", {n: percent(pilot[n])[members] for n in names}))

fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.6), sharey=True)
fig.subplots_adjust(left=0.085, right=0.99, top=0.8, bottom=0.17, wspace=0.08)
times = [seconds[f"M{m}"] for m in ORDERS]
lows, highs, labels = [], [], []
for ax, (title, errors) in zip(axes, panels, strict=True):
    medians = [float(np.median(errors[str(m)][np.isfinite(errors[str(m)])])) for m in ORDERS]
    model = float(np.median(errors["hero"][np.isfinite(errors["hero"])]))
    seas = errors["hero"].size
    ax.axvline(seconds["M6"], color=AXIS, ls=":", lw=1, zorder=1)
    ax.plot(times, medians, color=MUTED, lw=1, zorder=2)
    ax.scatter(times, medians, s=22, color="white", edgecolors=MUTED, linewidths=1, zorder=3)
    row = [ax.annotate(f"$M = {m}$" + ("" if (finite := int(np.isfinite(errors[str(m)]).sum())) == seas
                                       else f" ({finite}/{seas})"), (t, e), xytext=(5, 3), textcoords="offset points",
                       color=INK_2, fontsize=7) for m, t, e in zip(ORDERS, times, medians, strict=True)]
    ax.scatter(seconds["model"], model, s=90, marker="*", color=BLUE, edgecolors="white", linewidths=0.6, zorder=5)
    labels.append((ax, row, (seconds["model"], model)))
    ax.text(0.03, 0.04, f"model {model:.2g}%, beats $M = 3$\non {int((errors['hero'] < errors['3']).sum())} of {seas} seas",
            transform=ax.transAxes, ha="left", va="bottom", color=INK_2, fontsize=7)
    ax.set_title(title, loc="left", pad=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(0.8, 3.8)
    lows.append(min(*medians, model))
    highs.append(max(medians))
axes[0].set_ylim(min(lows) / 40, max(highs) * 6)
axes[0].set_ylabel(r"median error of $\eta$ at $T = 200$ (%)")
fig.supxlabel("runtime of one simulation to $T = 200$ (s)", fontsize=8.5, y=0.015)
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


# As in final-paper-plots/accuracy_vs_runtime.py: an order label that collides with the next one or with the star goes
# below left of its point.
for ax, row, star in labels:
    for label, following in zip(row, row[1:]):
        if label.get_window_extent().overlaps(following.get_window_extent()):
            label.xyann = (-5, -3)
            label.set(ha="right", va="top")
    for label in row:
        if label.get_window_extent().overlaps(marker_box(ax, star, 5)):
            label.xyann = (-5, -3)
            label.set(ha="right", va="top")
out = Path(__file__).resolve().parent / "jonswap-slope-laws-runtime"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
