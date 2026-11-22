"""Final surface error at T = 200 against single-rollout runtime: the retrain on the kernel-generated dataset
(outputs/c27_nested_b16_kernel_dataset_20261121) and the slope-law retrain on the old dataset, at the same epoch,
against Craig-Sulem orders M2-M5 on the same 32 cases per family. Y-axes are cropped to the M2-M5 band; the dashed
line is M3's error.

    uv run --no-sync temp-paper-plots/kernel_dataset_runtime.py [--epoch E] [--statistic "geometric mean"]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import LogLocator, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "outputs/jonswap_slope_panel_20261114"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"),
            ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP / TMA"))
ORDERS = (2, 3, 4, 5)
NEW, OLD = "#009e73", "#7a3fb0"


def typical_error(record: dict, statistic: str) -> float:
    """Median or geometric mean of the final eta error (%) over the cases that stayed finite."""
    errors = np.asarray([error for error in record["terminal_eta_errors"] if error is not None])
    return 100 * float(np.median(errors) if statistic == "median" else np.exp(np.log(errors).mean()))


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--epoch", type=int, default=max(
    (int(path.name.removeprefix("kernelds_epoch")) for path in PANEL.glob("kernelds_epoch*")
     if path.is_dir() and all((path / f"{family}.json").exists() for family, _ in FAMILIES)), default=None))
parser.add_argument("--statistic", choices=("median", "geometric mean"), default="median")
args = parser.parse_args()
# The old-dataset weight-1 retrain was scored from epoch 8; earlier epochs use the old-dataset weight 3 run.
OLD_TAG = "retrain" if (PANEL / f"retrain_epoch{args.epoch}/jonswap_tma.json").exists() else "w3scratch"
OLD_LABEL = "slope-law retrain" if OLD_TAG == "retrain" else "two-way weight 3"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
    "xtick.color": "#59616a", "ytick.color": "#59616a",
})
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
fig.subplots_adjust(left=0.10, right=0.98, top=0.79, bottom=0.12, hspace=0.38, wspace=0.27)
for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
    timing = json.loads((ROOT / f"outputs/final_paper_timing_ada_T200_lag/ada_{family}.json").read_text())
    seconds = {("model" if name.startswith("fourier") else name.split("_")[0]): float(np.median(record["seconds"]))
               for name, record in timing["families"][family]["methods"].items()}
    sweep = json.loads((PANEL / "classical_T200_lag/jonswap_tma.json" if family == "jonswap_tma" else
                        ROOT / f"outputs/final_paper_classical_kernel_T200_lag/{family}.json").read_text())["orders"]
    classical = {order: (seconds[f"M{order}"], typical_error(sweep[str(order)], args.statistic)) for order in ORDERS}
    m3 = classical[3][1]
    stars = [(label, color, typical_error(json.loads(
        (PANEL / f"{tag}_epoch{args.epoch}/{family}.json").read_text())["orders"]["hero"], args.statistic), offset)
        for label, color, tag, offset in (("New dataset", NEW, "kernelds", -0.025), ("Old dataset", OLD, OLD_TAG, 0.025))]
    ax.axhline(m3, color="#899198", ls="--", lw=0.9, zorder=1)
    ax.plot(*np.asarray(list(classical.values())).T, "o-", color="#899198", markerfacecolor="white", ms=5, lw=1,
            zorder=2)
    for order, (x, y) in classical.items():
        ax.annotate(f"M{order}", (x, y), xytext=(-24, -4) if order == 2 else (7, 4), textcoords="offset points", color="#667078", fontsize=10)
    for row, (label, color, error, offset) in enumerate(stars):
        ax.scatter(seconds["model"] + offset, error, s=150, marker="*", color=color, edgecolors="white",
                   linewidths=0.6, zorder=5)
        ax.text(0.97, 0.94 - 0.07 * row, f"{label}: {error:.2g}%  ({error / m3:.2f}× M3)", transform=ax.transAxes,
                ha="right", color=color, fontsize=9.5)
    errors = [y for _, y in classical.values()] + [error for _, _, error, _ in stars]
    log_low, log_high = np.log10([min(errors), max(errors)])
    span = log_high - log_low
    ax.set(yscale="log", xlim=(1.35, 1.1 * seconds["M5"]),
           ylim=(10**(log_low - 0.15 * span), 10**(log_high + 0.45 * span)))
    ax.yaxis.set_major_locator(LogLocator(numticks=6))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.grid(axis="y", lw=0.6)
    ax.set_title(title, loc="left", fontsize=13, pad=12)
    ax.set_title(f"neural model {seconds['model']:.2f} s", loc="right", fontsize=10, color="#777f86", pad=12)
    print(f"{family}: " + ", ".join(f"M{order} {x:.3f}s {y:.4g}%" for order, (x, y) in classical.items())
          + "; " + ", ".join(f"{label} {error:.4g}% ({error / m3:.2f}x M3)" for label, _, error, _ in stars))
fig.suptitle(f"New vs old training dataset, epoch {args.epoch}, against classical solvers, T = 200", x=0.10, y=0.965,
             ha="left", fontsize=18)
fig.text(0.10, 0.915, "RTX 6000 Ada · single-rollout runtime · same 32 test cases per family · "
         "stars share one runtime, offset for legibility", color="#59616a", fontsize=10.5)
fig.legend(handles=[
    Line2D([], [], color="#899198", marker="o", mfc="white", lw=1, label=f"Classical M2–M5 ({args.statistic})"),
    Line2D([], [], color="#899198", ls="--", lw=0.9, label="M3 error"),
    Line2D([], [], color=NEW, marker="*", ls="none", ms=12, label=f"New dataset (kernel-generated), epoch {args.epoch}"),
    Line2D([], [], color=OLD, marker="*", ls="none", ms=12, label=f"Old dataset ({OLD_LABEL}), epoch {args.epoch}"),
], loc="upper left", bbox_to_anchor=(0.09, 0.90), ncols=2, frameon=False, fontsize=10)
fig.supxlabel("Single-rollout runtime (seconds)", y=0.045, fontsize=12)
fig.supylabel(f"{args.statistic.capitalize()} final surface error (%)", x=0.02, fontsize=12)
for extension in ("png", "pdf"):
    fig.savefig(ROOT / f"temp-paper-plots/kernel-dataset-accuracy-vs-runtime.{extension}", dpi=180, facecolor="white")
plt.close(fig)
