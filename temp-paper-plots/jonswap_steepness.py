"""JONSWAP/TMA terminal error at T = 200 against peak steepness k_p H_s / 2, past the training cap of 0.08.

Seas from scripts/jonswap_steepness_sweep.py: the same base seas at every level of a sweep, only H_s changes; seas that
blow up in the dataset's adjustment stage are absent. Classical orders run batched at pad 8 (scripts/eval_classical_panel.py),
the paper model (epoch 38) on the optimized kernel. Columns split the seas by direction: all energy moving one way
(r = 0 or 1) or half each way (r = 1/2). Top: medians over the seas at each level. Bottom: each sea's model error over its
M3 error, one line per sea across levels, with the median in black.

    uv run --no-sync temp-paper-plots/jonswap_steepness.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final-paper-plots"))
from style import AXIS, BLUE, GRID, INK, INK_2, MUTED, TEXT_WIDTH, plt  # noqa: E402

# (archive, base-sea draw): _b and _c share their base seas (same seed), at 0.09-0.11 and 0.04-0.08.
SWEEPS = [(ROOT / "outputs/jonswap_steepness_sweep_20261112", 0), (ROOT / "outputs/jonswap_steepness_sweep_20261112_b", 1),
          (ROOT / "outputs/jonswap_steepness_sweep_20261112_c", 1)]
ORDERS = (2, 3, 4)
LABEL_OFFSETS = {2: 4, 3: -4, 4: 0}
TRAINING_MAX = 0.08
MIN_SEAS = 3

steepness, direction, sea, errors = [], [], [], {name: [] for name in [*map(str, ORDERS), "hero"]}
for sweep, draw in SWEEPS:
    with np.load(sweep / "jonswap_tma_trajs.npz") as saved:
        steepness.append(saved["steepness"])
        direction.append(saved["right_moving_fraction"])
        sea.append(100 * draw + saved["base_case"])
    record = {**json.loads((sweep / "classical/jonswap_tma.json").read_text())["orders"],
              **json.loads((sweep / "model/jonswap_tma.json").read_text())["orders"]}
    for name, values in errors.items():
        values.append(100 * np.asarray([np.inf if e is None else e for e in record[name]["terminal_eta_errors"]]))
steepness, direction, sea = map(np.concatenate, (steepness, direction, sea))
errors = {name: np.concatenate(values) for name, values in errors.items()}
ratio = errors["hero"] / errors["3"]

fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 5.2), sharey="row")
fig.subplots_adjust(left=0.1, right=0.985, top=0.9, bottom=0.14, hspace=0.12, wspace=0.08)
columns = (("one direction ($r = 0$ or $1$)", direction != 0.5), (r"two directions ($r = \frac{1}{2}$)", direction == 0.5))
for (top, bottom), (title, members) in zip(axes.T, columns, strict=True):
    levels = np.unique(steepness)
    counts = [int((members & (steepness == s)).sum()) for s in levels]
    levels = levels[np.asarray(counts) >= MIN_SEAS]
    at = [members & (steepness == s) for s in levels]
    for ax in (top, bottom):
        ax.axvspan(TRAINING_MAX + 0.005, 0.12, color=GRID, alpha=0.6, lw=0, zorder=0)
        ax.set_yscale("log")
        ax.set_xlim(0.025, 0.115)
    top.set_xticks(np.unique(steepness), [])
    bottom.set_xticks(np.unique(steepness), [f"{s:.2f}\n({n})" for s, n in zip(np.unique(steepness), counts, strict=True)])
    for m in ORDERS:
        values = [np.median(errors[str(m)][k]) for k in at]
        top.plot(levels, values, color=MUTED, lw=1, zorder=2)
        top.scatter(levels, values, s=14, color="white", edgecolors=MUTED, linewidths=0.9, zorder=3)
        top.annotate(f"$M = {m}$", (levels[0], values[0]), xytext=(-5, LABEL_OFFSETS[m]), textcoords="offset points",
                     ha="right", va="center", color=INK_2, fontsize=7)
    model = [np.median(errors["hero"][k]) for k in at]
    top.plot(levels, model, color=BLUE, lw=1.3, zorder=4)
    top.scatter(levels, model, s=55, marker="*", color=BLUE, edgecolors="white", linewidths=0.5, zorder=5)
    top.set_title(title, loc="left", pad=3)
    for one in np.unique(sea[members]):
        mine = members & (sea == one)
        order = np.argsort(steepness[mine])
        bottom.plot(steepness[mine][order], ratio[mine][order], color=BLUE, alpha=0.35, lw=0.7, marker="o", ms=2.2, zorder=2)
    bottom.plot(levels, [np.median(ratio[k]) for k in at], color=INK, lw=1.4, zorder=4)
    bottom.axhline(1, color=AXIS, ls="--", lw=0.8, zorder=1)
axes[0, 0].set_ylabel(r"median error of $\eta$ at $T = 200$ (%)")
axes[1, 0].set_ylabel(r"model error / $M = 3$ error")
fig.supxlabel(r"peak steepness $k_p H_s / 2$ (number of seas)", fontsize=8.5, y=0.015)
fig.legend(handles=[
    Line2D([], [], color=MUTED, lw=1, marker="o", mfc="white", mec=MUTED, ms=4, label="Craig–Sulem, order $M$"),
    Line2D([], [], color=BLUE, lw=1.3, marker="*", ms=8, mec="white", mew=0.5, label=r"learned surrogate $G_\theta$"),
    Line2D([], [], color=BLUE, alpha=0.35, lw=0.7, marker="o", ms=2.2, label="one sea"),
    Line2D([], [], color=INK, lw=1.4, label="median ratio"),
    plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.6, lw=0, label="beyond training steepness"),
], loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.0))
out = Path(__file__).resolve().parent / "jonswap-steepness-T200"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
