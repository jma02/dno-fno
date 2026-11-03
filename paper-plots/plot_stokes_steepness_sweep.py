"""Figure 12h: Stokes steepness sweep past the training range, neural network model vs classical orders, T = 200.

Data from scripts/stokes_steepness_sweep.py (deep water, depth 10, carrier modes 12/16/20) and
scripts/eval_classical_panel.py --hero-nnet 64. Shaded: k a above the training maximum 0.15. Hollow markers: amplitude
above the training cap 0.011494, so amplitude is extrapolated too. Cases whose M6 truth went non-finite are dropped.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dno-fno-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper-plots/figures"
CLASSICAL = (("1", "M1", "#86b6ef"), ("2", "M2", "#5598e7"), ("3", "M3", "#2a78d6"), ("4", "M4", "#1c5cab"),
             ("5", "M5", "#0d366b"))
MODEL = "#eb6834"
TRAINING_STEEPNESS, TRAINING_AMPLITUDE = 0.15, 0.011494

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", type=Path, default=ROOT / "outputs/stokes_steepness_sweep_20261103")
    parser.add_argument("--output-name", default="12h-stokes-steepness-sweep-T200")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
        "xtick.color": "#59616a", "ytick.color": "#59616a",
    })
    with np.load(args.sweep / "stokes_trajs.npz") as saved:
        modes, steepness, amplitudes = saved["carrier_modes"], saved["steepness"], saved["amplitudes"]
        valid = np.isfinite(saved["truth_eta"][-1]).all(-1)
    orders = json.loads((args.sweep / "errors/stokes.json").read_text())["orders"]
    errors = {key: 100 * np.array([np.nan if e is None else e for e in record["terminal_eta_errors"]], dtype=float)
              for key, record in orders.items()}
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.72, bottom=0.14, wspace=0.12)
    for ax, mode in zip(axes, np.unique(modes), strict=True):
        rows = (modes == mode) & valid
        x = steepness[rows]
        ax.axvspan(TRAINING_STEEPNESS, 0.40, color="#f3f1ec", zorder=0)
        ax.text(0.155, 0.03, "beyond\ntraining k a", transform=ax.get_xaxis_transform(), fontsize=9, color="#8a7f6a",
                va="bottom")
        ends = []
        for key, label, color, marker, size, lw in (*((k, n, c, "o", 5, 1.1) for k, n, c in CLASSICAL),
                                                    ("hero", "Model", MODEL, "*", 11, 3.2)):
            y = errors[key][rows]
            inside = amplitudes[rows] <= TRAINING_AMPLITUDE
            alpha = 1 if key == "hero" else 0.6
            ax.plot(x, y, color=color, lw=lw, alpha=alpha, zorder=6 if key == "hero" else 4)
            ax.plot(x[inside], y[inside], marker, color=color, ms=size, alpha=alpha, ls="none",
                    zorder=7 if key == "hero" else 5)
            ax.plot(x[~inside], y[~inside], marker, mfc="white", mec=color, ms=size, alpha=alpha, ls="none",
                    zorder=7 if key == "hero" else 5)
            last = np.flatnonzero(np.isfinite(y))[-1]
            ends.append((np.log10(y[last]), x[last], label, key == "hero"))
        ends.sort()
        for i in range(1, len(ends)):  # keep end labels at least 0.25 decades apart
            ends[i] = (max(ends[i][0], ends[i - 1][0] + 0.25), *ends[i][1:])
        for y_label, x_label, label, model in ends:
            ax.annotate(label, (x_label, 10**y_label), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color="#222831" if model else "#59616a", fontweight="bold" if model else None,
                        annotation_clip=False)
        ax.set(xscale="log", yscale="log", xlim=(0.027, 0.40), xlabel="Initial steepness k a")
        ax.grid(lw=0.6)
        ax.set_title(f"Carrier mode {mode}", loc="left", fontsize=13, pad=10)
        ax.set_title(f"a cap reached at k a = {mode * TRAINING_AMPLITUDE:.2f}", loc="right", fontsize=9.5,
                     color="#777f86", pad=10)
        print(f"mode {mode}: " + "; ".join(
            f"ka {s:.3f} model {errors['hero'][i]:.2e} M2 {errors['2'][i]:.2e} M3 {errors['3'][i]:.2e} "
            f"M4 {errors['4'][i]:.2e}" for i, s in zip(np.flatnonzero(rows), x)))
    axes[0].set_ylabel("Final surface error at T = 200 (%)", fontsize=12)
    fig.suptitle("Figure 12h · Stokes steepness sweep past the training range", x=0.07, y=0.965, ha="left", fontsize=19)
    fig.text(0.07, 0.885, "Deep water (h = 10), T = 200. Shaded: steeper than any training wave. "
             "Hollow: amplitude also above the training cap.", color="#59616a", fontsize=11)
    fig.legend(handles=[
        *(Line2D([], [], color=c, marker="o", ms=5, lw=1.1, alpha=0.6, label=f"Classical {n}") for _, n, c in CLASSICAL),
        Line2D([], [], color=MODEL, marker="*", ms=11, lw=3.2, label="Neural network model"),
    ], loc="upper left", bbox_to_anchor=(0.06, 0.865), ncols=6, frameon=False, fontsize=10)
    stem = OUT / args.output_name
    for extension in ("png", "pdf"):
        fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
