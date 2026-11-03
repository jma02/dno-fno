"""Figure 12g: terminal surface error against initial wave steepness, neural network model vs classical orders, T = 200.

Per case, steepness is k_p * a from the initial surface: k_p is the peak of the eta power spectrum (integer wavenumber
on the 2*pi domain) and a is half the crest-to-trough height. Tanaka is shallow (k_p h ~ 0.1), where the nonlinearity
that orders the errors is a/h instead (Spearman 0.92-0.97 for M1-M4 against 0.36-0.43 for k_p a). Errors are the 32-case panel errors from
scripts/eval_classical_panel.py; lines are least-squares power laws err ~ (k_p a)^p, labelled with p.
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
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"),
            ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP / TMA"))
SHALLOW = {"tanaka"}
# Ordinal one-hue ramp for classical order (light = low order), validated as an ordinal ramp on white.
CLASSICAL = (("1", "M1", "#86b6ef"), ("2", "M2", "#3987e5"), ("3", "M3", "#1c5cab"), ("4", "M4", "#0d366b"))
MODEL = "#eb6834"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, nargs="+", default=[
        ROOT / "outputs/hero_persistent_20261103/reference_T200", ROOT / "outputs/shared_samzheng_20261026/reference"],
        help="Directories searched in order for <family>_trajs.npz with a T=200 horizon.")
    parser.add_argument("--errors", type=Path, default=ROOT / "outputs/hero_persistent_20261103/accuracy_T200")
    parser.add_argument("--output-name", default="12g-steepness-vs-error-T200")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
        "xtick.color": "#59616a", "ytick.color": "#59616a",
    })
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.4))
    fig.subplots_adjust(left=0.10, right=0.93, top=0.80, bottom=0.14, hspace=0.62, wspace=0.30)
    for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
        source = next(path / f"{family}_trajs.npz" for path in args.references
                      if (path / f"{family}_trajs.npz").exists()
                      and np.load(path / f"{family}_trajs.npz")["times"][-1] == 200)
        with np.load(source) as saved:
            eta, depth = saved["truth_eta"][0], saved["depths"]
        peak = (np.abs(np.fft.rfft(eta, axis=-1))[:, 1:] ** 2).argmax(-1) + 1
        steepness = (eta.max(-1) - eta.min(-1)) / 2 * (1 / depth if family in SHALLOW else peak)
        orders = json.loads((args.errors / f"{family}.json").read_text())["orders"]
        errors = {key: 100 * np.array([np.nan if e is None else e for e in record["terminal_eta_errors"]])
                  for key, record in orders.items()}
        grid = np.geomspace(steepness.min(), steepness.max(), 50)
        ends = []
        for key, label, color, marker, size in (*((k, n, c, "o", 16) for k, n, c in CLASSICAL),
                                                ("hero", "Model", MODEL, "*", 85)):
            ok = np.isfinite(errors[key])
            slope, intercept = np.polyfit(np.log(steepness[ok]), np.log(errors[key][ok]), 1)
            ax.scatter(steepness[ok], errors[key][ok], s=size, marker=marker, color=color, alpha=0.95 if key == "hero" else 0.35,
                       edgecolors="white", linewidths=0.4, zorder=4 if key == "hero" else 3)
            ax.plot(grid, np.exp(intercept) * grid**slope, color=color, lw=3.6 if key == "hero" else 1.2,
                    alpha=1 if key == "hero" else 0.55, zorder=6 if key == "hero" else 5)
            ends.append((np.log10(np.exp(intercept) * grid[-1]**slope), f"{label}  p={slope:.1f}", key == "hero"))
        ends.sort()
        for i in range(1, len(ends)):  # keep line-end labels at least 0.07 of the log-y span apart
            gap = 0.07 * np.log10(np.nanmax(list(map(np.nanmax, errors.values()))) / np.nanmin(list(map(np.nanmin, errors.values()))))
            ends[i] = (max(ends[i][0], ends[i - 1][0] + gap), *ends[i][1:])
        for y, text, model in ends:
            ax.annotate(text, (grid[-1], 10**y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5,
                        color="#222831" if model else "#59616a", fontweight="bold" if model else None,
                        annotation_clip=False)
        steep = steepness >= np.quantile(steepness, 2 / 3)
        beats = {n: np.mean(errors["hero"][steep] < errors[k][steep]) for k, n, _ in CLASSICAL[1:3]}
        ax.text(0.0, -0.27, f"Steepest third: model beats M2 in {beats['M2']:.0%}, M3 in {beats['M3']:.0%} of cases",
                transform=ax.transAxes, fontsize=9, color="#222831")
        ax.set(xscale="log", yscale="log", xlabel="a / h  (half height over depth)" if family in SHALLOW else "k_p a")
        ax.grid(lw=0.6)
        ax.set_title(title, loc="left", fontsize=13, pad=12)
        ax.set_title("T = 200, 32 cases", loc="right", fontsize=10, color="#777f86", pad=12)
        print(f"{family}: {'a/h' if family in SHALLOW else 'k_p a'} {steepness.min():.3f}-{steepness.max():.3f}; steepest third model beats "
              + ", ".join(f"{n} {v:.0%}" for n, v in beats.items()))
    fig.suptitle("Figure 12g · Terminal error vs wave steepness", x=0.10, y=0.965, ha="left", fontsize=19)
    fig.text(0.10, 0.912, "Each point is one case; lines are power-law fits, error ∝ (k_p a)^p. "
             "A smaller p means error grows more slowly with steepness.", color="#59616a", fontsize=11)
    fig.legend(handles=[
        *(Line2D([], [], color=c, marker="o", ms=5, lw=1.2, alpha=0.55, label=f"Classical {n}") for _, n, c in CLASSICAL),
        Line2D([], [], color=MODEL, marker="*", ms=11, lw=3.6, label="Neural network model"),
    ], loc="upper left", bbox_to_anchor=(0.09, 0.895), ncols=5, frameon=False, fontsize=10)
    fig.supxlabel("Initial steepness: k_p a = peak wavenumber × half crest-to-trough height; a / h for shallow Tanaka",
                  y=0.025, fontsize=12)
    fig.supylabel("Final surface error at T = 200 (%)", x=0.02, fontsize=12)
    stem = OUT / args.output_name
    for extension in ("png", "pdf"):
        fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
