"""Terminal error at T = 200 against single-rollout runtime: learned surrogate vs Craig-Sulem orders M1-M5.

Errors are medians over the same 32 s004 test cases per family, relative to the FP64 pad-8 M6 reference.
The Ada stars use the carbs_045 network trained for three epochs on full-band labels with the data loss to k = 384
(fb_d384). Their shared runtime is the median of six warm single rollouts of the same network with the original
carbs_045 weights (three Tanaka and three Benjamin–Feir). All four families use the same kernel,
grid and 20,000 steps. Classical runtimes are per-family medians of three warm runs with the unpadded kernel.

    uv run --no-sync final-paper-plots/accuracy_vs_runtime.py

H100, whose build uses the hardware tanh.approx in the network's GELU and thread-block clusters for the solver's
stage-local exchanges; the series' trajectories match the RTX 6000 Ada's, and the model's panel is run on the H100:

    uv run --no-sync final-paper-plots/accuracy_vs_runtime.py --timings outputs/modal_h100_timing_T200_lag_cluster \
        --classical outputs/final_paper_classical_kernel_T200_lag --model outputs/modal_h100_lag_model_panel/model_panel \
        --xlim 0.8 2.9 --output accuracy-vs-runtime-h100
"""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.ticker import LogLocator, NullLocator

from style import AXIS, BLUE, INK_2, MUTED, TEXT_WIDTH, plt

ROOT = Path(__file__).resolve().parents[1]
ADA_TIMINGS = ROOT / "outputs/final_paper_timing_ada_T200_lag"
TEST_PANEL = ROOT / "outputs/test_panel_s004_32_T200"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"), ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP/TMA"))
ORDERS = range(1, 6)
MODEL = TEST_PANEL / "s004_c45_had0_normuon_fb_d384_e3_f32"


def median_percent(record: dict) -> float:
    """Median over the finite cases of the relative eta error at T = 200, in percent."""
    return 100 * float(np.median([e for e in record["terminal_eta_errors"] if e is not None]))


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--timings", type=Path, default=ADA_TIMINGS,
                    help="time_single_rollouts.py output, one <gpu>_<family>.json per family.")
parser.add_argument("--classical", type=Path, default=TEST_PANEL / "classical",
                    help="Classical panel of the test cases, one <family>.json per family.")
parser.add_argument("--model", type=Path, default=MODEL,
                    help="Panel of the model ('hero' order), one <family>.json per family.")
parser.add_argument("--output", default="accuracy-vs-runtime", help="Name of the PDF and PNG next to this script.")
parser.add_argument("--xlim", type=float, nargs=2, default=(0.8, 3.8), help="Runtime axis range in seconds.")
args = parser.parse_args()

carbs_seconds = []
if args.timings.resolve() == ADA_TIMINGS and args.model.resolve() == MODEL:
    for family in ("tanaka", "benjamin_feir"):
        path = ROOT / f"outputs/carbs045_timing_ada_T200_lag/ada_{family}.json"
        benchmark = json.loads(path.read_text())
        method, = benchmark["neural_runs"]
        carbs_seconds.extend(benchmark["families"][family]["methods"][method]["seconds"])

fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.6))
fig.subplots_adjust(left=0.09, right=0.985, top=0.88, bottom=0.1, hspace=0.42, wspace=0.2)
labels = []
for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
    methods = json.loads(next(args.timings.glob(f"*_{family}.json")).read_text())["families"][family]["methods"]
    seconds = {name.split("_")[0] if name.startswith("M") else "model": float(np.median(record["seconds"]))
               for name, record in methods.items()}
    if carbs_seconds:
        seconds["model"] = float(np.median(carbs_seconds))
    sweep = json.loads((args.classical / f"{family}.json").read_text())["orders"]
    model = json.loads((args.model / f"{family}.json").read_text())["orders"]["hero"]
    times = [seconds[f"M{m}"] for m in ORDERS]
    errors = [median_percent(sweep[str(m)]) for m in ORDERS]
    ax.axvline(seconds["M6"], color=AXIS, ls=":", lw=1, zorder=1)
    ax.plot(times, errors, color=MUTED, lw=1, zorder=2)
    ax.scatter(times, errors, s=22, color="white", edgecolors=MUTED, linewidths=1, zorder=3)
    row = [ax.annotate(f"$M = {m}$" + ("" if sweep[str(m)]["finite"] == 32 else f" ({sweep[str(m)]['finite']}/32)"),
                       (t, e), xytext=(5, 3), textcoords="offset points", color=INK_2, fontsize=7)
           for m, t, e in zip(ORDERS, times, errors, strict=True)]
    model_error = median_percent(model)
    ax.scatter(seconds["model"], model_error, s=90, marker="*", color=BLUE, edgecolors="white", linewidths=0.6, zorder=5)
    model_label = ax.annotate(f"{model_error:.2g}%", (seconds["model"], model_error), xytext=(-6, -3),
                              textcoords="offset points", ha="right", va="top", color=INK_2, fontsize=7)
    labels.append((ax, row, model_label, list(zip(times, errors)), (seconds["model"], model_error)))
    ax.set_title(title, loc="left", pad=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(*args.xlim)
    ax.set_ylim(min(*errors, model_error) / 4, max(errors) * 8)
fig.supxlabel("wall-clock seconds per rollout", fontsize=8.5, y=0.015)
fig.supylabel(r"median relative error of $\eta$ (%) at dimensionless time $T = 200$", fontsize=8.5, x=0.012)
fig.legend(handles=[
    Line2D([], [], color=MUTED, lw=1, marker="o", mfc="white", mec=MUTED, ms=4.5, label="Craig–Sulem series, order $M$"),
    Line2D([], [], color=BLUE, marker="*", ls="none", ms=9, mec="white", mew=0.6, label=r"learned surrogate $G_\theta$"),
    Line2D([], [], color=AXIS, ls=":", lw=1, label="reference solver ($M = 6$)"),
], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995))
fig.canvas.draw()


def marker_box(ax: Axes, point: tuple[float, float], radius: float) -> Bbox:
    """Square of half-width radius (points) around a data point, in display coordinates."""
    x, y = ax.transData.transform(point)
    r = radius * fig.dpi / 72
    return Bbox.from_extents(x - r, y - r, x + r, y + r)


# Where two orders lie close in both runtime and error, the earlier label goes below left of its point, as does an
# order label over the star. The model's label then takes the first corner of the star clear of every order's label
# and marker.
for ax, row, model_label, points, star in labels:
    for label, following in zip(row, row[1:]):
        if label.get_window_extent().overlaps(following.get_window_extent()):
            label.xyann = (-5, -3)
            label.set(ha="right", va="top")
    for label in row:
        if label.get_window_extent().overlaps(marker_box(ax, star, 5)):
            label.xyann = (-5, -3)
            label.set(ha="right", va="top")
    taken = [*(marker_box(ax, point, 4) for point in points), *(label.get_window_extent() for label in row)]
    for xytext, ha, va in (((-6, -3), "right", "top"), ((6, 3), "left", "bottom"), ((6, -3), "left", "top"),
                           ((-6, 3), "right", "bottom")):
        model_label.xyann = xytext
        model_label.set(ha=ha, va=va)
        if not any(model_label.get_window_extent().overlaps(box) for box in taken):
            break
    else:
        model_label.xyann = (-6, -3)
        model_label.set(ha="right", va="top")
out = Path(__file__).resolve().parent / args.output
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
