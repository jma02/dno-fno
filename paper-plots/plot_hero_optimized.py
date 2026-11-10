"""Figure 12f (default, all families at T = 200) / 12e: the epoch-37 neural network model against classical CS orders,
both on the optimized kernel. 12e (Stokes and JONSWAP at T = 20):
    --timings outputs/hero_persistent_20261103 --classical outputs/classical_persistent_20261102/accuracy_pad8 \
    --output-name 12e-nn-vs-classical --title "Figure 12e · Neural network model vs classical solvers" --hero-label "128-case median"
14e (steep-Stokes test split, hero and retrained model; same kernel, so the retrained model shares the hero's runtime):
    --classical outputs/steep_stokes_figures_20261105/accuracy_T200 \
    --retrained outputs/steep_stokes_figures_20261105/panel_retrained_epoch38_T200 --retrained-label "Retrained, epoch 38" \
    --hero-label "hero, epoch 37 · 32-case median" --output-name 14e-steep-stokes-nn-vs-classical-T200 \
    --title "Figure 14e · Retrained model vs hero and classical solvers, T = 200"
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
from matplotlib.ticker import LogLocator, MaxNLocator, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper-plots/figures"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"),
            ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP / TMA"))
ORDERS = (1, 2, 3, 4, 5)
# Pinned 128-case median final eta error (%) of the model (experiments-2026-10-27 row 10:18), used when the classical
# JSON has no 32-case "hero" entry. The optimized kernel reproduces that model to 1e-7 (Stokes) / 2e-5 (Tanaka).
RETRAINED = "#7a3fb0"
HERO_ERROR = {"stokes": 0.0004123, "tanaka": 0.01002, "benjamin_feir": 0.02137, "jonswap_tma": 0.006756}


def typical_error(record: dict, statistic: str) -> float:
    """Median or geometric mean of the final eta error (%) over the cases that stayed finite."""
    errors = np.asarray([error for error in record["terminal_eta_errors"] if error is not None])
    return 100 * float(np.median(errors) if statistic == "median" else np.exp(np.log(errors).mean()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, default=ROOT / "outputs/hero_persistent_20261103/timing_T200")
    parser.add_argument("--classical", type=Path, default=ROOT / "outputs/hero_persistent_20261103/accuracy_T200")
    parser.add_argument("--output-name", default="12f-nn-vs-classical-T200")
    parser.add_argument("--title", default="Figure 12f · Neural network model vs classical solvers, T = 200")
    parser.add_argument("--hero-label", default="32-case median", help="Case count behind the hero error, for the legend.")
    parser.add_argument("--retrained", type=Path, help="Panel directory whose 'hero' entries are a second model to overlay.")
    parser.add_argument("--retrained-label", default="Retrained model")
    parser.add_argument("--statistic", choices=("median", "geometric mean"), default="median",
                        help="Per-family summary of the case errors. The Stokes median sits on the moderate/steep boundary.")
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
        path = args.timings / f"persistent_{family}.json"
        partial = not path.exists()
        run = json.loads((path if not partial else args.timings / f"persistent_{family}_partial.json").read_text())
        timing = run["families"][family]
        seconds = {("hero" if name.startswith("fourier") else name.split("_")[0]): float(np.median(record["seconds"]))
                   for name, record in timing["methods"].items()}
        sweep = json.loads((args.classical / f"{family}.json").read_text())["orders"]
        cases = len(sweep["1"]["terminal_eta_errors"])
        classical = [(seconds[f"M{order}"], typical_error(sweep[str(order)], args.statistic), sweep[str(order)]["finite"])
                     for order in ORDERS]
        ax.axvline(seconds["M6"], color="#aab2b9", ls=":", lw=1.2, zorder=1)
        ax.axvline(seconds["M2"], color="#c45b22", ls="--", lw=0.9, alpha=0.6, zorder=1)
        ax.plot(*np.asarray(classical)[:, :2].T, "o-", color="#899198", markerfacecolor="white", ms=5, lw=1)
        for order, (x, y, finite) in zip(ORDERS, classical, strict=True):
            ax.annotate(f"M{order}" + ("" if finite == cases else f" ({finite}/{cases} finite)"), (x, y),
                        xytext={2: (-24, -26), 3: (6, -12)}.get(order, (6, -2)), textcoords="offset points", color="#667078", fontsize=10)
        hero_error = typical_error(sweep["hero"], args.statistic) if "hero" in sweep else HERO_ERROR[family]
        after = (seconds["hero"], hero_error)
        ax.scatter(*after, s=130, marker="*", color="none" if args.retrained else "#222831",
                   edgecolors="#222831" if args.retrained else "white", linewidths=0.9 if args.retrained else 0.6, zorder=6)
        errors = [y for _, y, _ in classical] + [hero_error]
        if args.retrained:
            retrained_error = typical_error(json.loads((args.retrained / f"{family}.json").read_text())["orders"]["hero"],
                                            args.statistic)
            ax.scatter(after[0], retrained_error, s=130, marker="*", color=RETRAINED, edgecolors="white", linewidths=0.6, zorder=5)
            ax.text(0.97, 0.94, f"{args.retrained_label}: {retrained_error:.2g}% · hero {hero_error:.2g}%",
                    transform=ax.transAxes, ha="right", color=RETRAINED, fontsize=9)
            errors.append(retrained_error)
        ax.text(0.03, 0.145, f"Neural network model: {after[0]:.3g} s", transform=ax.transAxes, color="#222831", fontsize=9)
        ax.text(0.03, 0.085, f"vs M2 {seconds['M2']:.3g} s: {100 * (after[0] / seconds['M2'] - 1):+.1f}%  ·  "
                f"vs M3 {seconds['M3']:.3g} s: {100 * (after[0] / seconds['M3'] - 1):+.1f}%",
                transform=ax.transAxes, color="#c45b22", fontsize=9)
        if partial:
            ax.text(0.03, 0.025, "M2–M6 times from Tanaka (GPU busy); model, M1 one repeat",
                    transform=ax.transAxes, color="#8a6d1f", fontsize=8.5, style="italic")
        log_low, log_high = np.log10([min(errors), max(errors)])
        span = max(log_high - log_low, 0.5)
        ax.set(yscale="log", xlim=(0, 1.08 * seconds["M6"]),
               ylim=(10**(log_low - 0.35 * span), 10**(log_high + 0.20 * span)))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", lw=0.6)
        ax.set_title(title, loc="left", fontsize=13, pad=12)
        ax.set_title(f"T = {timing['horizon']:g}", loc="right", fontsize=10, color="#777f86", pad=12)
        print(f"{family}: " + ", ".join(f"M{order} {x:.4f}s {y:.4g}%" for order, (x, y, _) in zip(ORDERS, classical))
              + f"; model {after[0]:.4f}s {hero_error:.4g}%"
              + (" (partial)" if partial else ""))
    fig.suptitle(args.title, x=0.10, y=0.965, ha="left", fontsize=19)
    fig.text(0.10, 0.91, "RTX 6000 Ada · Single-rollout runtime · FP64 classical solvers, FP64 integrator with FP32 network",
             color="#59616a", fontsize=11)
    fig.legend(handles=[
        Line2D([], [], color="#899198", marker="o", mfc="white", lw=1, label=f"Classical ({args.statistic}, same cases as the model)"),
        Line2D([], [], color="#aab2b9", ls=":", lw=1.2, label="M6 time"),
        Line2D([], [], color="#c45b22", ls="--", lw=0.9, alpha=0.6, label="M2 time"),
        Line2D([], [], color="#222831", marker="*", ls="none", ms=11, label=f"Neural network model ({args.hero_label})",
               mfc="none" if args.retrained else "#222831"),
        *([Line2D([], [], color=RETRAINED, marker="*", ls="none", ms=11, label=f"{args.retrained_label} · 32-case {args.statistic}")]
          if args.retrained else []),
    ], loc="upper left", bbox_to_anchor=(0.09, 0.895), ncols=2, frameon=False, fontsize=10)
    fig.supxlabel("Single-rollout runtime (seconds)", y=0.045, fontsize=12)
    fig.supylabel(f"{args.statistic.capitalize()} final surface error (%)", x=0.02, fontsize=12)
    stem = OUT / args.output_name
    for extension in ("png", "pdf"):
        fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
