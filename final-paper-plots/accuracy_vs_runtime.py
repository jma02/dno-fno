"""Surface error against single-rollout runtime: learned surrogate vs Craig-Sulem orders M1-M5.

The Ada and H100 plots report median terminal relative L2 errors in eta over the same 32 s004 test cases
per family against FP64 pad-8 M6. Each GPU scores and times the epoch-10 weight EMA of
s004_c45_had0_normuon_fb_d384_e10_f32. Runtimes use a separate case per family. Each x coordinate is the median
of three synchronized warm batch-one rollouts (1024 grid points, 20,000 steps, 251 saved frames) with the
exact 128-channel cooperative kernel or the unpadded classical kernel. The dotted line times unpadded M6.

    uv run --no-sync final-paper-plots/accuracy_vs_runtime.py

Focused rogue waves (scripts/eval_focused_horizon.py): 16 cases per depth. Time the first available
case of each depth in the T=200 archive to the shared cutoff and the depth group's median crest time.
The crest errors themselves use each case's own highest valid M6 crest, not the median time.

    GPU=GPU-<uuid> scripts/time_focused_panel.sh
    uv run --no-sync scripts/eval_focused_horizon.py --optimized
    uv run --no-sync final-paper-plots/accuracy_vs_runtime.py --focused

The H100 build uses tanh.approx in GELU and thread-block clusters for the solver's stage-local exchanges.
Both plots use the same classical errors.

    uv run --no-sync final-paper-plots/accuracy_vs_runtime.py --timings outputs/modal_h100_timing_T200_exact_w128_e10 \
        --model outputs/modal_h100_e10_test_panel_T200_exact_w128 \
        --xlim 0.8 2.9 --output accuracy-vs-runtime-h100
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.ticker import LogLocator, NullLocator

from style import AXIS, BLUE, INK_2, MUTED, TEXT_WIDTH, error_label, plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.held_out_figures import FOCUSED, TAG, focused_panels, runtime_samples  # noqa: E402

ADA_TIMINGS = ROOT / "outputs/ada_e10_timing_T200_exact_w128"
TEST_PANEL = ROOT / "outputs/test_panel_s004_32_T200"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"), ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP/TMA"))
ORDERS = range(1, 6)
MODEL = ROOT / "outputs/ada_e10_test_panel_T200_exact_w128"
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--focused", action="store_true", help="Plot the two focused-wave depths at both evaluation times.")
parser.add_argument("--timings", type=Path, help="Batch-one time_single_rollouts.py output directory.")
parser.add_argument("--classical", type=Path,
                    help="Classical panel of the test cases, one <family>.json per family.")
parser.add_argument("--model", type=Path, help="Panel of the model ('hero' order), one <family>.json per family.")
parser.add_argument("--output", help="Name of the PDF and PNG, relative to this script or absolute.")
parser.add_argument("--xlim", type=float, nargs=2, help="Runtime axis range in seconds.")
args = parser.parse_args()

timings = args.timings or (FOCUSED / "ada_timings" if args.focused else ADA_TIMINGS)
classical_dir = args.classical or (FOCUSED / "classical_optimized" if args.focused else TEST_PANEL / "classical")
model_dir = args.model or (FOCUSED / TAG if args.focused else MODEL)

fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.1 if args.focused else 4.6))
fig.subplots_adjust(left=0.09, right=0.985, top=0.89 if args.focused else 0.88,
                    bottom=0.19 if args.focused else 0.1, hspace=0.42, wspace=0.2)
if args.focused:
    panels = focused_panels(timings, classical_dir, model_dir)
    fig.supxlabel("wall-clock seconds per rollout on RTX 6000 Ada", fontsize=8.5, y=0.11)
    fig.supylabel(r"median relative $L^2$ error of $\eta$ against padded M6", fontsize=8.5, x=0.012, y=0.54)
    fig.text(0.09, 0.06, r"Focused waves, 16 per depth. All 32 padded M6 references remain valid through $T=53.6$.",
             fontsize=7.5, color=INK_2)
    fig.text(0.09, 0.028, r"Bottom row errors use each wave's highest valid M6 crest. Timings use the median crest time "
             r"($76.8$ finite, $80$ deep).", fontsize=7.5, color=INK_2)
else:
    panels = []
    for family, title in FAMILIES:
        path, = timings.glob(f"*_{family}.json")
        timing = json.loads(path.read_text())
        if not panels:
            fig.supxlabel(f"wall-clock seconds per rollout on {timing['device']}", fontsize=8.5, y=0.015)
        seconds, samples = runtime_samples(timing, family, classical_dir, model_dir, "terminal")
        panels.append((title, seconds, samples, (0.8, 3.8)))
    fig.supylabel(r"median relative error of $\eta$ at dimensionless time $T = 200$", fontsize=8.5, x=0.012)

labels = []
for ax, (title, seconds, samples, xlim) in zip(axes.flat, panels, strict=True):
    errors = np.nanmedian(samples[:5], axis=1)
    model_error = np.nanmedian(samples[-1])
    finite = np.isfinite(samples).sum(axis=1)
    n = samples.shape[1]
    times = [seconds[f"M{m}"] for m in ORDERS]
    ax.axvline(seconds["M6"], color=AXIS, ls=":", lw=1, zorder=1)
    if args.focused and finite[5] < n:
        ax.annotate(f"unpadded M6 failed in {n - finite[5]}/{n} cases", (seconds["M6"], 1),
                    xycoords=("data", "axes fraction"), xytext=(-4, -4), textcoords="offset points",
                    ha="right", va="top", color=INK_2, fontsize=7)
    ax.plot(times, errors, color=MUTED, lw=1, zorder=2)
    ax.scatter(times, errors, s=22, color="white", edgecolors=MUTED, linewidths=1, zorder=3)
    row = [ax.annotate(f"$M = {m}$" + ("" if finite[m-1] == n else f" ({finite[m-1]}/{n})"),
                       (t, e), xytext=(5, 3), textcoords="offset points", color=INK_2, fontsize=7)
           for m, t, e in zip(ORDERS, times, errors, strict=True)]
    ax.scatter(seconds["model"], model_error, s=90, marker="*", color=BLUE, edgecolors="white", linewidths=0.6, zorder=5)
    model_label = ax.annotate(f"${error_label(model_error)}$", (seconds["model"], model_error), xytext=(-6, -3),
                              textcoords="offset points", ha="right", va="top", color=INK_2, fontsize=7)
    labels.append((ax, row, model_label, list(zip(times, errors)), (seconds["model"], model_error)))
    ax.set_title(title, loc="left", pad=3)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(*(args.xlim or xlim))
    ax.set_ylim(min(*errors, model_error) / 4, max(errors) * 8)
if args.focused:
    for pair in axes:
        bounds = np.asarray([ax.get_ylim() for ax in pair])
        for ax in pair:
            ax.set_ylim(bounds[:, 0].min(), bounds[:, 1].max())
fig.legend(handles=[
    Line2D([], [], color=MUTED, lw=1, marker="o", mfc="white", mec=MUTED, ms=4.5, label="Craig–Sulem series, order $M$"),
    Line2D([], [], color=BLUE, marker="*", ls="none", ms=9, mec="white", mew=0.6, label=r"learned surrogate $G_\theta$"),
    Line2D([], [], color=AXIS, ls=":", lw=1,
           label="unpadded $M = 6$ (time only)" if args.focused else "reference solver ($M = 6$)"),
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
default = "accuracy-vs-runtime-focused" if args.focused else "accuracy-vs-runtime"
out = Path(__file__).resolve().parent / (args.output or default)
fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
fig.savefig(out.with_suffix(".png"))
