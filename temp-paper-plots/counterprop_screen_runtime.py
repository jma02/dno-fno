"""One-epoch counter-propagating loss-weight screen in the style of figure 12b and the retrain's 14e-style plot: final
surface error at T = 200 against single-rollout runtime for each one-epoch arm (weight 1, 3, 6 or 10 on the
counter-propagating rows, seed 0, outputs/c27_counterprop_w<W>_scratch1_20261117), the slope-law retrain's latest
epoch scored on all four families, the paper model (epoch 38) and Craig-Sulem orders M2-M5, on the 32 stratified test
cases of each family. The JONSWAP/TMA panel is also split into its 11 two-way and 21 one-way seas.

Every network has the paper model's architecture and lagged kernel, so all share its runtime from the paper's
RTX 6000 Ada timing run (outputs/final_paper_timing_ada_T200_lag). Arms appear once all four families are scored.

    uv run --no-sync temp-paper-plots/counterprop_screen_runtime.py [--statistic "geometric mean"]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "outputs/jonswap_slope_panel_20261114"
FAMILIES = ("stokes", "tanaka", "benjamin_feir", "jonswap_tma")
ORDERS = (2, 3, 4, 5)
RETRAINED, PAPER = "#7a3fb0", "#222831"
# One hue, light to dark with the weight, and a distinct marker per arm.
ARMS = ((1, "Weight 1 · control", "#5b7a93", "s"), (3, "Weight 3", "#2f6a9e", "o"),
        (6, "Weight 6", "#1d4f80", "D"), (10, "Weight 10", "#0f3459", "^"))
two_way = np.array(["__right_0p5" in group for group in json.loads(
    (PANEL / "reference_T200/jonswap_tma_summary.json").read_text())["evaluation_source"]["selected_parameter_group_ids"]])
PANELS = (("stokes", "Stokes", np.s_[:]), ("tanaka", "Tanaka", np.s_[:]),
          ("benjamin_feir", "Benjamin–Feir", np.s_[:]), ("jonswap_tma", "JONSWAP / TMA", np.s_[:]),
          ("jonswap_tma", "JONSWAP / TMA · two-way", two_way),
          ("jonswap_tma", "JONSWAP / TMA · one-way", ~two_way))


def typical_error(record: dict, cases: slice | np.ndarray, statistic: str) -> float:
    """Median or geometric mean of the final eta error (%) over the selected cases that stayed finite."""
    errors = np.asarray(record["terminal_eta_errors"], float)[cases]
    errors = errors[np.isfinite(errors)]
    return 100 * float(np.median(errors) if statistic == "median" else np.exp(np.log(errors).mean()))


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--statistic", choices=("median", "geometric mean"), default="median")
args = parser.parse_args()
epoch = max(int(path.name.removeprefix("retrain_epoch")) for path in PANEL.glob("retrain_epoch*")
            if path.is_dir() and all((path / f"{family}.json").exists() for family in FAMILIES))
arms = [(ROOT / f"outputs/c27_counterprop_w{weight}_scratch1_20261117/panel_T200", label, color, marker)
        for weight, label, color, marker in ARMS]
arms = [arm for arm in arms if all((arm[0] / f"{family}.json").exists() for family in FAMILIES)]
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
    "xtick.color": "#59616a", "ytick.color": "#59616a",
})
fig, axes = plt.subplots(2, 3, figsize=(17, 10.5))
fig.subplots_adjust(left=0.07, right=0.985, top=0.79, bottom=0.10, hspace=0.40, wspace=0.22)
for ax, (family, title, cases) in zip(axes.flat, PANELS, strict=True):
    timing = json.loads((ROOT / f"outputs/final_paper_timing_ada_T200_lag/ada_{family}.json").read_text())
    seconds = {("model" if name.startswith("fourier") else name.split("_")[0]): float(np.median(record["seconds"]))
               for name, record in timing["families"][family]["methods"].items()}
    sweep = json.loads((PANEL / "classical_T200_lag/jonswap_tma.json" if family == "jonswap_tma" else
                        ROOT / f"outputs/final_paper_classical_kernel_T200_lag/{family}.json").read_text())["orders"]
    classical = [(seconds[f"M{order}"], typical_error(sweep[str(order)], cases, args.statistic)) for order in ORDERS]
    neural = [
        ("Paper model, epoch 38", PAPER, "*", sweep["hero"]),
        (f"Retrain, epoch {epoch}", RETRAINED, "*",
         json.loads((PANEL / f"retrain_epoch{epoch}/{family}.json").read_text())["orders"]["hero"]),
        *[(label, color, marker, json.loads((run / f"{family}.json").read_text())["orders"]["hero"])
          for run, label, color, marker in arms],
    ]
    points = [(typical_error(record, cases, args.statistic), label, color, marker) for label, color, marker, record in neural]
    ax.axvline(seconds["M6"], color="#aab2b9", ls=":", lw=1.2, zorder=1)
    ax.axvline(seconds["M2"], color="#c45b22", ls="--", lw=0.9, alpha=0.6, zorder=1)
    ax.plot(*np.asarray(classical).T, "o-", color="#899198", markerfacecolor="white", ms=5, lw=1)
    for order, (x, y) in zip(ORDERS, classical, strict=True):
        ax.annotate(f"M{order}", (x, y), xytext={2: (-24, -14), 3: (6, -12)}.get(order, (6, -2)),
                    textcoords="offset points", color="#667078", fontsize=10)
    for error, label, color, marker in points:
        star = marker == "*"
        ax.scatter(seconds["model"], error, s=130 if star else 40, marker=marker,
                   color="none" if color == PAPER else color, edgecolors=PAPER if color == PAPER else "white",
                   linewidths=0.9 if color == PAPER else 0.6, zorder=6 if color == PAPER else 5)
    # Every network shares one runtime, so labels fan out to the right with leader lines (figure 12b).
    label_y = np.linspace(0.93, 0.93 - 0.112 * (len(points) - 1), len(points))
    for (error, label, color, _), y in zip(sorted(points, reverse=True), label_y, strict=True):
        ax.annotate(f"{label}\n{error:.3g}%", (seconds["model"], error), xytext=(0.66, y), textcoords="axes fraction",
                    ha="left", va="center", color=color, fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": 0.7, "alpha": 0.6, "relpos": (0, 0.5)},
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=7)
    ax.text(0.03, 0.05, f"Networks {seconds['model']:.3g} s · M2 {seconds['M2']:.3g} s · M3 {seconds['M3']:.3g} s",
            transform=ax.transAxes, color="#c45b22", fontsize=9)
    errors = [y for _, y in classical] + [error for error, *_ in points]
    log_low, log_high = np.log10([min(errors), max(errors)])
    span = max(log_high - log_low, 0.5)
    ax.set(yscale="log", xlim=(0, 1.75 * seconds["M6"]),
           ylim=(10**(log_low - 0.30 * span), 10**(log_high + 0.15 * span)))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(LogLocator(numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", lw=0.6)
    ax.set_title(title, loc="left", fontsize=13, pad=12)
    ax.set_title(f"{np.ones(32, bool)[cases].sum()} cases", loc="right", fontsize=10, color="#777f86", pad=12)
    print(f"{title}: " + ", ".join(f"M{order} {y:.4g}%" for order, (_, y) in zip(ORDERS, classical))
          + "; " + ", ".join(f"{label} {error:.4g}%" for error, label, *_ in points))
fig.suptitle("Counter-propagating loss weight, one epoch from scratch, vs retrain and classical solvers, T = 200",
             x=0.07, y=0.965, ha="left", fontsize=19)
fig.text(0.07, 0.915, f"RTX 6000 Ada · Single-rollout runtime, shared by every network · {args.statistic.capitalize()} "
         "over the panel's cases · JONSWAP / TMA on the slope-law test split · Seed 0, retrain recipe · Weight EMA",
         color="#59616a", fontsize=11)
fig.legend(handles=[
    Line2D([], [], color="#899198", marker="o", mfc="white", lw=1, label=f"Classical ({args.statistic}, same cases)"),
    Line2D([], [], color="#aab2b9", ls=":", lw=1.2, label="M6 time"),
    Line2D([], [], color="#c45b22", ls="--", lw=0.9, alpha=0.6, label="M2 time"),
    Line2D([], [], color=PAPER, marker="*", ls="none", ms=11, mfc="none", label="Paper model, epoch 38"),
    Line2D([], [], color=RETRAINED, marker="*", ls="none", ms=11, label=f"Slope-law retrain (weight 1), epoch {epoch}"),
    *[Line2D([], [], color=color, marker=marker, ls="none", ms=7, label=f"{label} · epoch 1")
      for _, label, color, marker in arms],
], loc="upper left", bbox_to_anchor=(0.06, 0.90), ncols=3, frameon=False, fontsize=10)
fig.supxlabel("Single-rollout runtime (seconds)", y=0.03, fontsize=12)
fig.supylabel(f"{args.statistic.capitalize()} final surface error (%)", x=0.01, fontsize=12)
stem = "counterprop-screen-accuracy-vs-runtime" + ("" if args.statistic == "median" else "-geomean")
for extension in ("png", "pdf"):
    fig.savefig(ROOT / f"temp-paper-plots/{stem}.{extension}", dpi=180, facecolor="white")
plt.close(fig)
