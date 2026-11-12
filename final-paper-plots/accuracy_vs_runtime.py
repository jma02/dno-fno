"""Terminal error at T = 200 against single-rollout runtime: learned surrogate vs Craig-Sulem orders M1-M5.

Every point uses the optimized GPU kernel (FP64 integrator, FP32 network, no padding of the classical series), on the same
32 test-split cases per family, against the FP64 pad-8 M6 reference, whose runtime (unpadded) is the dotted line.
Runtimes are one simulation, median of three runs.

    uv run --no-sync final-paper-plots/accuracy_vs_runtime.py
"""
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator

from style import AXIS, BLUE, INK_2, MUTED, TEXT_WIDTH, plt

ROOT = Path(__file__).resolve().parents[1]
TIMINGS = ROOT / "outputs/hero_persistent_20261103/timing_T200"
CLASSICAL = ROOT / "outputs/final_paper_classical_kernel_T200"
MODEL = ROOT / "outputs/steep_stokes_figures_20261105/panel_retrained_epoch38_T200"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"), ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP/TMA"))
ORDERS = range(1, 6)


def median_percent(record: dict) -> float:
    """Median over the finite cases of the relative eta error at T = 200, in percent."""
    return 100 * float(np.median([e for e in record["terminal_eta_errors"] if e is not None]))


fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.6))
fig.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.1, hspace=0.42, wspace=0.2)
for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
    methods = json.loads((TIMINGS / f"persistent_{family}.json").read_text())["families"][family]["methods"]
    seconds = {name.split("_")[0] if name.startswith("M") else "model": float(np.median(record["seconds"]))
               for name, record in methods.items()}
    sweep = json.loads((CLASSICAL / f"{family}.json").read_text())["orders"]
    model = json.loads((MODEL / f"{family}.json").read_text())["orders"]["hero"]
    times = [seconds[f"M{m}"] for m in ORDERS]
    errors = [median_percent(sweep[str(m)]) for m in ORDERS]
    ax.axvline(seconds["M6"], color=AXIS, ls=":", lw=1, zorder=1)
    ax.plot(times, errors, color=MUTED, lw=1, zorder=2)
    ax.scatter(times, errors, s=22, color="white", edgecolors=MUTED, linewidths=1, zorder=3)
    for m, t, e in zip(ORDERS, times, errors, strict=True):
        finite = sweep[str(m)]["finite"]
        label = f"$M = {m}$" + ("" if finite == 32 else f" ({finite}/32)")
        ax.annotate(label, (t, e), xytext=(5, 3), textcoords="offset points", color=INK_2, fontsize=7)
    model_error = median_percent(model)
    ax.scatter(seconds["model"], model_error, s=90, marker="*", color=BLUE, edgecolors="white", linewidths=0.6, zorder=5)
    ax.annotate(f"{model_error:.2g}%", (seconds["model"], model_error), xytext=(-6, -3), textcoords="offset points",
                ha="right", va="top", color=INK_2, fontsize=7)
    ax.set_title(title, loc="left", pad=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(1.0, 5.2)
    ax.set_ylim(min(*errors, model_error) / 4, max(errors) * 8)
fig.supxlabel("runtime of one simulation to $T = 200$ (s)", fontsize=8.5, y=0.015)
fig.supylabel(r"median relative error of $\eta$ at $T = 200$ (%)", fontsize=8.5, x=0.012)
fig.legend(handles=[
    Line2D([], [], color=MUTED, lw=1, marker="o", mfc="white", mec=MUTED, ms=4.5, label="Craig–Sulem series, order $M$"),
    Line2D([], [], color=BLUE, marker="*", ls="none", ms=9, mec="white", mew=0.6, label=r"learned surrogate $G_\theta$"),
    Line2D([], [], color=AXIS, ls=":", lw=1, label="reference solver ($M = 6$)"),
], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995))
out = Path(__file__).resolve().parent / "accuracy-vs-runtime"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
