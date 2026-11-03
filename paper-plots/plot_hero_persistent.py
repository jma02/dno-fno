"""Figure 12e: the epoch-37 hero on the persistent cooperative kernel against classical CS orders on the same kernel."""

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
# Figure 12d's optimized hero (XLA graph with CUDA custom calls; experiments-2026-10-27 row 10:18): single-rollout
# seconds and the pinned 128-case median final eta error in percent. The persistent kernel reproduces that hero to
# 1e-7 (Stokes) / 2e-5 (Tanaka) relative at the final frame, so its error is the same. Panels at another horizon
# (Stokes/JONSWAP to T=200) take the hero's 32-case error from the classical JSON's "hero" entry and drop the 12d star.
PREVIOUS_SECONDS = {"stokes": 0.6561, "tanaka": 6.318, "benjamin_feir": 6.338, "jonswap_tma": 0.6528}
PREVIOUS_HORIZON = {"stokes": 20, "tanaka": 200, "benjamin_feir": 200, "jonswap_tma": 20}
HERO_ERROR = {"stokes": 0.0004123, "tanaka": 0.01002, "benjamin_feir": 0.02137, "jonswap_tma": 0.006756}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, default=ROOT / "outputs/hero_persistent_20261103")
    parser.add_argument("--classical", type=Path, default=ROOT / "outputs/classical_persistent_20261102/accuracy_pad8")
    parser.add_argument("--output-name", default="12e-hero-persistent")
    parser.add_argument("--title", default="Figure 12e · Hero on the persistent kernel")
    parser.add_argument("--hero-label", default="128-case median", help="Case count behind the hero error, for the legend.")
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
        classical = [(seconds[f"M{order}"], 100 * sweep[str(order)]["median_finite"], sweep[str(order)]["finite"])
                     for order in ORDERS]
        ax.axvline(seconds["M6"], color="#aab2b9", ls=":", lw=1.2, zorder=1)
        ax.axvline(seconds["M2"], color="#c45b22", ls="--", lw=0.9, alpha=0.6, zorder=1)
        ax.plot(*np.asarray(classical)[:, :2].T, "o-", color="#899198", markerfacecolor="white", ms=5, lw=1)
        for order, (x, y, finite) in zip(ORDERS, classical, strict=True):
            ax.annotate(f"M{order}" + ("" if finite == 32 else f" ({finite}/32 finite)"), (x, y),
                        xytext={2: (-24, -26), 3: (6, -12)}.get(order, (6, -2)), textcoords="offset points", color="#667078", fontsize=10)
        hero_error = 100 * sweep["hero"]["median_finite"] if "hero" in sweep else HERO_ERROR[family]
        after = (seconds["hero"], hero_error)
        before = (PREVIOUS_SECONDS[family], hero_error) if timing["horizon"] == PREVIOUS_HORIZON[family] else None
        if before:
            ax.annotate("", xy=after, xytext=before, arrowprops={"arrowstyle": "->", "color": "#222831", "lw": 1}, zorder=3)
            ax.scatter(*before, s=110, marker="*", facecolors="white", edgecolors="#222831", linewidths=0.9, zorder=4)
        ax.scatter(*after, s=130, marker="*", color="#222831", edgecolors="white", linewidths=0.6, zorder=5)
        ax.text(0.03, 0.145, f"Hero: {before[0]:.3g} → {after[0]:.3g} s ({100 * (after[0] / before[0] - 1):+.1f}%)"
                if before else f"Hero: {after[0]:.3g} s (32-case error)", transform=ax.transAxes, color="#222831", fontsize=9)
        ax.text(0.03, 0.085, f"vs M2 {seconds['M2']:.3g} s: {100 * (after[0] / seconds['M2'] - 1):+.1f}%  ·  "
                f"vs M3 {seconds['M3']:.3g} s: {100 * (after[0] / seconds['M3'] - 1):+.1f}%",
                transform=ax.transAxes, color="#c45b22", fontsize=9)
        if partial:
            ax.text(0.03, 0.025, "M2–M6 times from Tanaka (GPU busy); hero, M1 one repeat",
                    transform=ax.transAxes, color="#8a6d1f", fontsize=8.5, style="italic")
        errors = [y for _, y, _ in classical] + [hero_error]
        log_low, log_high = np.log10([min(errors), max(errors)])
        span = max(log_high - log_low, 0.5)
        ax.set(yscale="log", xlim=(0, 1.08 * max(seconds["M6"], before[0] if before else 0)),
               ylim=(10**(log_low - 0.35 * span), 10**(log_high + 0.20 * span)))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.yaxis.set_major_locator(LogLocator(numticks=5))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", lw=0.6)
        ax.set_title(title, loc="left", fontsize=13, pad=12)
        ax.set_title(f"T = {timing['horizon']:g}", loc="right", fontsize=10, color="#777f86", pad=12)
        print(f"{family}: " + ", ".join(f"M{order} {x:.4f}s {y:.4g}%" for order, (x, y, _) in zip(ORDERS, classical))
              + f"; hero {before[0] if before else float('nan'):.4f} -> {after[0]:.4f}s {hero_error:.4g}%"
              + (" (partial)" if partial else ""))
    fig.suptitle(args.title, x=0.10, y=0.965, ha="left", fontsize=19)
    fig.text(0.10, 0.91, "RTX 6000 Ada · Hero and classical on one persistent cooperative kernel · Single-rollout timing"
             " · Same epoch-37 weight EMA", color="#59616a", fontsize=11)
    fig.legend(handles=[
        Line2D([], [], color="#899198", marker="o", mfc="white", lw=1, label="Classical (persistent kernel, 32-case median)"),
        Line2D([], [], color="#aab2b9", ls=":", lw=1.2, label="M6 time"),
        Line2D([], [], color="#c45b22", ls="--", lw=0.9, alpha=0.6, label="M2 time"),
        Line2D([], [], color="#222831", marker="*", mfc="white", ls="none", ms=11,
               label="Hero · Fig. 12d optimized inference"),
        Line2D([], [], color="#222831", marker="*", ls="none", ms=11, label=f"Hero · persistent kernel ({args.hero_label})"),
    ], loc="upper left", bbox_to_anchor=(0.09, 0.895), ncols=2, frameon=False, fontsize=10)
    fig.supxlabel("Single-rollout runtime (seconds)", y=0.045, fontsize=12)
    fig.supylabel("Median final surface error (%)", x=0.02, fontsize=12)
    stem = OUT / args.output_name
    for extension in ("png", "pdf"):
        fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
