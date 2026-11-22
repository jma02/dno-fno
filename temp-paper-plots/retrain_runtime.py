"""Figure 14e style for the slope-law retrain (outputs/c27_nested_b16_jonswap_slope_20261114): final surface error at
T = 200 against single-rollout runtime for one epoch of the retrain (filled star), the paper model (epoch 38, outlined
star) and Craig-Sulem orders M1-M5, on the 32 stratified test cases of each family.

Optimized lagged kernel, with the RTX 6000 Ada runtimes of the paper's timing run (outputs/final_paper_timing_ada_T200_lag);
the retrain has the paper model's architecture and kernel, so it shares that runtime. Stokes, Tanaka and Benjamin-Feir
errors come from the paper's panel (outputs/final_paper_classical_kernel_T200_lag), JONSWAP/TMA errors from the
slope-law test split (outputs/jonswap_slope_panel_20261114/classical_T200_lag), and the retrain's from the per-epoch
scorer (outputs/jonswap_slope_panel_20261114/retrain_epoch<E>). The epoch defaults to the latest one scored on all four
families.

    uv run --no-sync temp-paper-plots/retrain_runtime.py [--epoch E] [--statistic "geometric mean"]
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
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"),
            ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP / TMA"))
ORDERS = (1, 2, 3, 4, 5)
RETRAINED = "#7a3fb0"
WEIGHT3 = "#009e73"


def typical_error(record: dict, statistic: str) -> float:
    """Median or geometric mean of the final eta error (%) over the cases that stayed finite."""
    errors = np.asarray([error for error in record["terminal_eta_errors"] if error is not None])
    return 100 * float(np.median(errors) if statistic == "median" else np.exp(np.log(errors).mean()))


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--epoch", type=int, default=max(
    (int(path.name.removeprefix("retrain_epoch")) for path in PANEL.glob("retrain_epoch*")
     if path.is_dir() and all((path / f"{family}.json").exists() for family, _ in FAMILIES)), default=None))
parser.add_argument("--weight3-epoch", type=int, default=max(
    (int(path.name.removeprefix("w3scratch_epoch")) for path in PANEL.glob("w3scratch_epoch*")
     if path.is_dir() and all((path / f"{family}.json").exists() for family, _ in FAMILIES)), default=None),
    help="Epoch of the counter-propagating weight 3 retrain (w3scratch) to overlay.")
parser.add_argument("--statistic", choices=("median", "geometric mean"), default="median")
args = parser.parse_args()
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
    "xtick.color": "#59616a", "ytick.color": "#59616a",
})
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.subplots_adjust(left=0.10, right=0.98, top=0.76, bottom=0.12, hspace=0.38, wspace=0.27)
for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
    timing = json.loads((ROOT / f"outputs/final_paper_timing_ada_T200_lag/ada_{family}.json").read_text())
    seconds = {("model" if name.startswith("fourier") else name.split("_")[0]): float(np.median(record["seconds"]))
               for name, record in timing["families"][family]["methods"].items()}
    sweep = json.loads((PANEL / "classical_T200_lag/jonswap_tma.json" if family == "jonswap_tma" else
                        ROOT / f"outputs/final_paper_classical_kernel_T200_lag/{family}.json").read_text())["orders"]
    cases = len(sweep["1"]["terminal_eta_errors"])
    classical = [(seconds[f"M{order}"], typical_error(sweep[str(order)], args.statistic), sweep[str(order)]["finite"])
                 for order in ORDERS]
    paper_error = typical_error(sweep["hero"], args.statistic)
    retrained = json.loads((PANEL / f"retrain_epoch{args.epoch}/{family}.json").read_text())["orders"]["hero"]
    retrained_error = typical_error(retrained, args.statistic)
    weight3 = json.loads((PANEL / f"w3scratch_epoch{args.weight3_epoch}/{family}.json").read_text())["orders"]["hero"]
    weight3_error = typical_error(weight3, args.statistic)
    ax.axvline(seconds["M6"], color="#aab2b9", ls=":", lw=1.2, zorder=1)
    ax.axvline(seconds["M2"], color="#c45b22", ls="--", lw=0.9, alpha=0.6, zorder=1)
    ax.plot(*np.asarray(classical)[:, :2].T, "o-", color="#899198", markerfacecolor="white", ms=5, lw=1)
    for order, (x, y, finite) in zip(ORDERS, classical, strict=True):
        ax.annotate(f"M{order}" + ("" if finite == cases else f" ({finite}/{cases} finite)"), (x, y),
                    xytext={2: (-24, -26), 3: (6, -12)}.get(order, (6, -2)), textcoords="offset points",
                    color="#667078", fontsize=10)
    ax.scatter(seconds["model"], paper_error, s=130, marker="*", color="none", edgecolors="#222831", linewidths=0.9,
               zorder=6)
    ax.scatter(seconds["model"], retrained_error, s=130, marker="*", color=RETRAINED, edgecolors="white",
               linewidths=0.6, zorder=5)
    ax.scatter(seconds["model"], weight3_error, s=130, marker="*", color=WEIGHT3, edgecolors="white", linewidths=0.6,
               zorder=5)
    ax.text(0.97, 0.94, f"Retrain, epoch {args.epoch}: {retrained_error:.2g}% · paper model {paper_error:.2g}%"
            + ("" if retrained["finite"] == cases else f" ({retrained['finite']}/{cases} finite)"),
            transform=ax.transAxes, ha="right", color=RETRAINED, fontsize=9)
    ax.text(0.97, 0.87, f"Weight 3, epoch {args.weight3_epoch}: {weight3_error:.2g}%"
            + ("" if weight3["finite"] == cases else f" ({weight3['finite']}/{cases} finite)"),
            transform=ax.transAxes, ha="right", color=WEIGHT3, fontsize=9)
    ax.text(0.03, 0.145, f"Neural network model: {seconds['model']:.3g} s", transform=ax.transAxes, color="#222831",
            fontsize=9)
    ax.text(0.03, 0.085, f"vs M2 {seconds['M2']:.3g} s: {100 * (seconds['model'] / seconds['M2'] - 1):+.1f}%  ·  "
            f"vs M3 {seconds['M3']:.3g} s: {100 * (seconds['model'] / seconds['M3'] - 1):+.1f}%",
            transform=ax.transAxes, color="#c45b22", fontsize=9)
    errors = [y for _, y, _ in classical] + [paper_error, retrained_error, weight3_error]
    log_low, log_high = np.log10([min(errors), max(errors)])
    span = max(log_high - log_low, 0.5)
    ax.set(yscale="log", xlim=(0, 1.08 * seconds["M6"]),
           ylim=(10**(log_low - 0.35 * span), 10**(log_high + 0.20 * span)))
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(LogLocator(numticks=5))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", lw=0.6)
    ax.set_title(title, loc="left", fontsize=13, pad=12)
    ax.set_title("T = 200" + (" · slope-law test split" if family == "jonswap_tma" else ""), loc="right", fontsize=10,
                 color="#777f86", pad=12)
    print(f"{family}: " + ", ".join(f"M{order} {x:.3f}s {y:.4g}%" for order, (x, y, _) in zip(ORDERS, classical))
          + f"; model {seconds['model']:.3f}s, paper {paper_error:.4g}%, retrain epoch {args.epoch} {retrained_error:.4g}%, "
          f"weight 3 epoch {args.weight3_epoch} {weight3_error:.4g}%")
fig.suptitle(f"Slope-law retrain, epoch {args.epoch}, vs paper model and classical solvers, T = 200", x=0.10, y=0.965,
             ha="left", fontsize=19)
fig.text(0.10, 0.91, "RTX 6000 Ada · Single-rollout runtime · FP64 classical solvers, FP64 integrator with FP32 network",
         color="#59616a", fontsize=11)
fig.legend(handles=[
    Line2D([], [], color="#899198", marker="o", mfc="white", lw=1, label=f"Classical ({args.statistic}, same cases as the model)"),
    Line2D([], [], color="#aab2b9", ls=":", lw=1.2, label="M6 time"),
    Line2D([], [], color="#c45b22", ls="--", lw=0.9, alpha=0.6, label="M2 time"),
    Line2D([], [], color="#222831", marker="*", ls="none", ms=11, mfc="none",
           label=f"Paper model, epoch 38 · 32-case {args.statistic}"),
    Line2D([], [], color=RETRAINED, marker="*", ls="none", ms=11, label=f"Retrain, epoch {args.epoch} · 32-case {args.statistic}"),
    Line2D([], [], color=WEIGHT3, marker="*", ls="none", ms=11,
           label=f"Weight 3 retrain, epoch {args.weight3_epoch} · 32-case {args.statistic}"),
], loc="upper left", bbox_to_anchor=(0.09, 0.895), ncols=2, frameon=False, fontsize=10)
fig.supxlabel("Single-rollout runtime (seconds)", y=0.045, fontsize=12)
fig.supylabel(f"{args.statistic.capitalize()} final surface error (%)", x=0.02, fontsize=12)
for extension in ("png", "pdf"):
    fig.savefig(ROOT / f"temp-paper-plots/retrain-accuracy-vs-runtime.{extension}", dpi=180, facecolor="white")
plt.close(fig)
