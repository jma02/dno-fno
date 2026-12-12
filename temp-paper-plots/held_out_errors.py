"""Terminal surface errors e_theta(200) of the paper model and the Craig-Sulem orders on a test-only family (hump, the
shallow-water Gaussian humps released from rest, or focused, the focused rogue-wave groups), one panel per depth
group, cases sorted by their M3 error. Orders not yet scored are left out.

    uv run --no-sync temp-paper-plots/held_out_errors.py --family focused
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "final-paper-plots")]
from style import BLUE, GRID, INK_2, TEXT_WIDTH, plt  # noqa: E402

TAG = "s004_c45_had0_normuon_fb_d384_e10_f32"
PANELS = {"hump": "hump_shallow_test_panel_32_T200", "focused": "focused_test_panel_32_T200"}
# M6 is the reference operator (only its padding differs), so it matches the reference to ~1e-12 and is left out.
ORDER_GRAYS = {"1": "#d4d3cc", "2": "#b3b2aa", "3": "#8f8e86", "4": "#6b6a63", "5": "#2e2d29"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--family", default="hump", choices=["hump", "focused"])
family = parser.parse_args().family
panel = ROOT / "outputs" / PANELS[family]
groups = np.asarray(json.loads((panel / f"{family}_summary.json").read_text())["evaluation_source"]
                    ["selected_parameter_group_ids"])
orders = json.loads((panel / f"classical/{family}.json").read_text())["orders"]
classical = {order: np.asarray(orders[order]["terminal_eta_errors"], dtype=float) for order in ORDER_GRAYS
             if order in orders}
model = np.asarray(json.loads((panel / TAG / f"{family}.json").read_text())["orders"]["hero"]["terminal_eta_errors"],
                   dtype=float)
GROUPS = tuple(group for group in ("shallow", "finite", "deep") if group in groups)
fig, axes = plt.subplots(1, len(GROUPS), figsize=(TEXT_WIDTH, 2.6), sharey=True, squeeze=False)
axes = axes[0]
fig.subplots_adjust(left=0.085, right=0.99, top=0.76, bottom=0.1, wspace=0.08)
for ax, group in zip(axes, GROUPS, strict=True):
    members = np.flatnonzero(groups == group)
    members = members[np.argsort(classical["3"][members])]
    position = np.arange(members.size)
    for order, errors in classical.items():
        ax.plot(position, errors[members], "o-", color=ORDER_GRAYS[order], ms=3, lw=0.8, label=f"$M = {order}$")
    ax.plot(position, model[members], "D-", color=BLUE, ms=3.5, lw=1.1, label=r"learned surrogate")
    beats = int(np.sum(model[members] < classical["3"][members]))
    ratio = float(np.exp(np.mean(np.log(model[members] / classical["3"][members]))))
    ax.set_title(f"{group} water", loc="left", pad=13)
    ax.text(0, 1.02, f"geomean / M3 = {ratio:.2g}, beats M3 {beats}/{members.size}", transform=ax.transAxes,
            ha="left", va="bottom", color=INK_2, fontsize=7)
    ax.set_yscale("log")
    ax.set_xticks([])
    ax.set_xlabel("cases, by M3 error", labelpad=2)
    ax.grid(axis="y", color=GRID, lw=0.5)
axes[0].set_ylabel(r"$e_\theta(200)$")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.075, 1.0))
out = Path(__file__).resolve().parent / f"{family}-errors"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
