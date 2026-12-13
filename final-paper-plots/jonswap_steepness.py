"""JONSWAP/TMA terminal error at T = 200 against steepness, below, inside and past the s004 training range.

Seas from scripts/jonswap_steepness_sweep.py: the same base seas at every level k_p H_s / 2 of a sweep, only H_s
changes; seas that blow up in the dataset's adjustment stage are absent. The x axis is the s004 law's variable, the
per-direction RMS slope s = (H_s / 4) sqrt(sum_k f_k k^2) sqrt(max(r, 1 - r)), which training drew from [0.04, 0.06].
Classical orders run batched at pad 8 (scripts/eval_classical_panel.py), the paper model (carbs_045's recipe trained in
full float32 on s004) on the optimized kernel. Columns split the seas by direction: all energy moving one way (r = 0
or 1) or half each way (r = 1/2). Top: medians over the seas of each sweep level, at the level's median s. Bottom:
each sea's model error over its M3 error, one line per sea, with the per-level median in black.

    uv run --no-sync final-paper-plots/jonswap_steepness.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, LogLocator, NullLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.gen_data.jonswap_tma import JonswapTmaParameters, ResolvedBand, jonswap_tma_spectrum  # noqa: E402
from solver.gen_data.jonswap_tma_sampling import SLOPE_BOUNDS  # noqa: E402
from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS  # noqa: E402
from style import AXIS, BLUE, GRID, INK, INK_2, TEXT_WIDTH, plt  # noqa: E402

# (archive, base-sea draw): _b and _c share their base seas (same seed), at 0.09-0.11 and 0.04-0.08.
SWEEPS = [(ROOT / "outputs/jonswap_steepness_sweep_20261112", 0), (ROOT / "outputs/jonswap_steepness_sweep_20261112_b", 1),
          (ROOT / "outputs/jonswap_steepness_sweep_20261112_c", 1)]
MODEL = "s004_c45_f32"
ORDERS = {2: "#e07937", 3: "#c46016", 4: "#9b4e1a"}  # the error-vs-time ramp's steps for M = 2, 3, 4
MIN_SEAS = 3

numerics = PAPER_ROLLOUT_NUMERICS["jonswap_tma"]
band = ResolvedBand(numerics.length, numerics.target_maximum_wavenumber)
level, slope, direction, sea, errors = [], [], [], [], {name: [] for name in [*map(str, ORDERS), "hero"]}
for sweep, draw in SWEEPS:
    with np.load(sweep / "jonswap_tma_trajs.npz") as saved:
        level.append(saved["steepness"])
        direction.append(saved["right_moving_fraction"])
        sea.append(100 * draw + saved["base_case"])
        for h, hs, kp, gamma, r in zip(saved["depths"], saved["significant_height"], saved["peak_wavenumber"],
                                       saved["peak_enhancement"], saved["right_moving_fraction"], strict=True):
            spectrum = jonswap_tma_spectrum(JonswapTmaParameters(
                depth=float(h), significant_height=1.0, peak_wavenumber=float(kp), peak_enhancement=float(gamma),
                right_moving_fraction=float(r)), band=band)
            slope.append(hs / 4 * np.sqrt(np.sum(spectrum.energy_fractions * spectrum.wavenumbers ** 2) * max(r, 1 - r)))
    record = {**json.loads((sweep / "classical/jonswap_tma.json").read_text())["orders"],
              **json.loads((sweep / MODEL / "jonswap_tma.json").read_text())["orders"]}
    for name, values in errors.items():
        values.append(np.asarray([np.inf if e is None else e for e in record[name]["terminal_eta_errors"]]))
level, direction, sea = map(np.concatenate, (level, direction, sea))
slope = np.asarray(slope)
errors = {name: np.concatenate(values) for name, values in errors.items()}
ratio = errors["hero"] / errors["3"]

halo = [patheffects.withStroke(linewidth=3.2, foreground="white")]
fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.0), sharex=True, sharey="row")
fig.subplots_adjust(left=0.1, right=0.985, top=0.885, bottom=0.095, hspace=0.12, wspace=0.08)
columns = (("one direction ($r = 0$ or $1$)", direction != 0.5), (r"two directions ($r = \frac{1}{2}$)", direction == 0.5))
for (top, bottom), (title, members) in zip(axes.T, columns, strict=True):
    at = [members & (level == s) for s in np.unique(level)]
    at = [k for k in at if k.sum() >= MIN_SEAS]
    x = [np.median(slope[k]) for k in at]
    for ax in (top, bottom):
        ax.axvspan(*SLOPE_BOUNDS, color=GRID, alpha=0.7, lw=0, zorder=0)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    for m, color in ORDERS.items():
        values = [np.median(errors[str(m)][k]) for k in at]
        top.plot(x, values, color=color, lw=1, zorder=2)
        top.scatter(x, values, s=13, color="white", edgecolors=color, linewidths=0.9, zorder=3)
        top.annotate(f"$M = {m}$", (x[0], values[0]), xytext=(-5, {2: 4, 3: -4, 4: 0}[m]), textcoords="offset points",
                     ha="right", va="center", color=INK_2, fontsize=7)
    model = [np.median(errors["hero"][k]) for k in at]
    top.plot(x, model, color=BLUE, lw=1.5, path_effects=halo, zorder=4)
    top.scatter(x, model, s=50, marker="*", color=BLUE, edgecolors="white", linewidths=0.5, zorder=5)
    top.set_title(title, loc="left", pad=3)
    for one in np.unique(sea[members]):
        mine = members & (sea == one)
        order = np.argsort(slope[mine])
        bottom.plot(slope[mine][order], ratio[mine][order], color=BLUE, alpha=0.3, lw=0.7, marker="o", ms=2, zorder=2)
    bottom.plot(x, [np.median(ratio[k]) for k in at], color=INK, lw=1.4, zorder=4)
    bottom.axhline(1, color=AXIS, ls="--", lw=0.8, zorder=1)
axes[0, 0].set_xlim(0.018, 0.09)
axes[1, 0].xaxis.set_major_locator(FixedLocator([0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]))
axes[0, 0].set_ylabel(r"median relative error of $\eta$ at $T = 200$")
axes[1, 0].set_ylabel(r"model error / $M = 3$ error")
fig.supxlabel(r"per-direction RMS slope $s$", fontsize=8.5, y=0.015)
fig.legend(handles=[
    Line2D([], [], color=ORDERS[3], lw=1, marker="o", mfc="white", mec=ORDERS[3], ms=4, label="Craig–Sulem, order $M$"),
    Line2D([], [], color=BLUE, lw=1.5, marker="*", ms=8, mec="white", mew=0.5, label=r"learned surrogate $G_\theta$"),
    Line2D([], [], color=BLUE, alpha=0.3, lw=0.7, marker="o", ms=2, label="one sea"),
    Line2D([], [], color=INK, lw=1.4, label="median ratio"),
    Rectangle((0, 0), 1, 1, color=GRID, alpha=0.7, lw=0, label="training range of $s$"),
], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.995), handlelength=2.2, columnspacing=1.5)
out = Path(__file__).resolve().parent / "jonswap-steepness"
for extension in ("pdf", "png"):
    fig.savefig(out.with_suffix(f".{extension}"))
for title, members in columns:
    print(title, " ".join(f"s {np.median(slope[k]):.3f}: {np.median(ratio[k]):.2f}x M3 ({k.sum()})"
                          for k in (members & (level == s) for s in np.unique(level)) if k.sum() >= MIN_SEAS))
