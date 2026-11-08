"""Figure 14f: the hero (epoch 37) and classical orders on each case of the steep-Stokes test split, by steepness.

Same 32 cases and T = 200 errors as the Stokes panel of 14e (outputs/steep_stokes_figures_20261105/accuracy_T200), so
each 14e point is the median of one curve here. Deep and finite-depth groups get one panel each; k a, k h and a/h are
read off each case's initial surface.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dno-fno-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "outputs/steep_stokes_figures_20261105"
OUT = ROOT / "paper-plots/figures"
CLASSICAL = (("1", "M1", "#86b6ef"), ("2", "M2", "#5598e7"), ("3", "M3", "#2a78d6"), ("4", "M4", "#1c5cab"),
             ("5", "M5", "#0d366b"))
MODEL = "#eb6834"
TRAINING_STEEPNESS, TRAINING_AMPLITUDE = 0.15, 0.011494
XTICKS = (0.03, 0.05, 0.1, 0.15, 0.25)

if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
        "xtick.color": "#59616a", "ytick.color": "#59616a",
    })
    with np.load(DATA / "reference_T200/stokes_trajs.npz") as saved:
        eta0, depth = saved["truth_eta"][0], saved["depths"]
    mode = np.abs(np.fft.rfft(eta0, axis=-1))[:, 1:].argmax(-1) + 1
    amplitude = (eta0.max(-1) - eta0.min(-1)) / 2
    steepness = mode * amplitude
    groups = np.asarray(json.loads((DATA / "hero_epoch37_new_split_stokes_summary.json").read_text())
                        ["evaluation_source"]["selected_parameter_group_ids"])
    orders = json.loads((DATA / "accuracy_T200/stokes.json").read_text())["orders"]
    errors = {key: 100 * np.asarray(record["terminal_eta_errors"], dtype=float) for key, record in orders.items()}
    fig, axes = plt.subplots(1, 2, figsize=(16, 6.2), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.89, top=0.72, bottom=0.14, wspace=0.33)
    for ax, (prefix, title) in zip(axes, (("deep", "Deep water (k h 28-323)"),
                                          ("finite", "Finite depth (k h 0.9-4.3, a/h up to 0.22)")), strict=True):
        rows = np.flatnonzero(np.char.startswith(groups, prefix))
        rows = rows[np.argsort(steepness[rows])]
        x, inside = steepness[rows], amplitude[rows] <= TRAINING_AMPLITUDE
        ax.axvspan(TRAINING_STEEPNESS, 0.29, color="#f3f1ec", zorder=0)
        ax.text(0.155, 0.03, "steep groups\n(beyond training k a)", transform=ax.get_xaxis_transform(), fontsize=9,
                color="#8a7f6a", va="bottom")
        ends = []
        for key, label, color, marker, size, lw in (*((k, n, c, "o", 5, 1.1) for k, n, c in CLASSICAL),
                                                    ("hero", "Model", MODEL, "*", 11, 3.2)):
            y = errors[key][rows]
            alpha, z = (1, 6) if key == "hero" else (0.6, 4)
            ax.plot(x, y, color=color, lw=lw, alpha=alpha, zorder=z)
            ax.plot(x[inside], y[inside], marker, color=color, ms=size, alpha=alpha, ls="none", zorder=z + 1)
            ax.plot(x[~inside], y[~inside], marker, mfc="white", mec=color, ms=size, alpha=alpha, ls="none", zorder=z + 1)
            ends.append((np.log10(y[-1]), x[-1], f"{label} (median {np.median(y):.2g}%)" if np.median(y) < 100 else f"{label} (median {np.median(y):.0f}%)", key == "hero"))
        ends.sort()
        for i in range(1, len(ends)):  # keep end labels at least 0.3 decades apart
            ends[i] = (max(ends[i][0], ends[i - 1][0] + 0.3), *ends[i][1:])
        for y_label, x_label, label, model in ends:
            ax.annotate(label, (x_label, 10**y_label), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color="#222831" if model else "#59616a",
                        fontweight="bold" if model else None, annotation_clip=False)
        ax.set(xscale="log", yscale="log", xlim=(0.027, 0.29), xlabel="Initial steepness k a")
        ax.set_xticks(XTICKS, [f"{tick:g}" for tick in XTICKS])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.grid(lw=0.6)
        ax.set_title(f"{title} · {rows.size} cases", loc="left", fontsize=13, pad=10)
        print(f"{prefix}: " + "; ".join(f"ka {s:.3f} kh {mode[i] * depth[i]:.2f} model {errors['hero'][i]:.2e} "
                                        f"M2 {errors['2'][i]:.2e} M3 {errors['3'][i]:.2e}" for i, s in zip(rows, x)))
    axes[0].set_ylabel("Final surface error at T = 200 (%)", fontsize=12)
    fig.suptitle("Figure 14f · Hero on the steep-Stokes test split, case by case", x=0.07, y=0.965, ha="left", fontsize=19)
    fig.text(0.07, 0.885, "The 32 test cases of 14e, T = 200, hero (epoch 37) trained on k a <= 0.15. "
             "Medians in the labels are 14e's points split by depth. Hollow: taller than any training wave (a > 0.0115).",
             color="#59616a", fontsize=11)
    fig.legend(handles=[
        *(Line2D([], [], color=c, marker="o", ms=5, lw=1.1, alpha=0.6, label=f"Classical {n}") for _, n, c in CLASSICAL),
        Line2D([], [], color=MODEL, marker="*", ms=11, lw=3.2, label="Neural network model"),
    ], loc="upper left", bbox_to_anchor=(0.06, 0.865), ncols=6, frameon=False, fontsize=10)
    stem = OUT / "14f-stokes-test-split-by-steepness-T200"
    for extension in ("png", "pdf"):
        fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
