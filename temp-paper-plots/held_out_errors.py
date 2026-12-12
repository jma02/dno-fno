"""Surface errors on a held-out family by depth, with cases sorted by M3 error within each comparison.

For focused waves, run scripts/eval_focused_horizon.py first. The fixed-time and crest-time scores
use the same 32 cases; the latter uses each reference's highest crest before its first invalid frame.

    uv run --no-sync temp-paper-plots/held_out_errors.py --family focused
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "final-paper-plots")]
from style import BLUE, GRID, INK, INK_2, TEXT_WIDTH, plt  # noqa: E402

TAG = "s004_c45_had0_normuon_fb_d384_e10_f32"
PANELS = {"hump": "hump_shallow_test_panel_32_T200", "focused": "focused_horizon_32"}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--family", default="hump", choices=PANELS)
family = parser.parse_args().family
focused = family == "focused"
panel = ROOT / "outputs" / PANELS[family]
summary = json.loads((panel / f"{family}_summary.json").read_text())
source = summary["evaluation_source"]
groups = np.asarray(source["selected_parameter_group_ids"])
orders = json.loads((panel / f"classical/{family}.json").read_text())["orders"]
hero = json.loads((panel / TAG / f"{family}.json").read_text())["orders"]["hero"]
# M6 supplies the reference; only M1-M5 are competitors.
colors = (("#749a86", "#598872", "#38745a", "#245f48", "#124633") if focused else
          ("#d4d3cc", "#b3b2aa", "#8f8e86", "#6b6a63", "#2e2d29"))
GROUPS = tuple(group for group in ("shallow", "finite", "deep") if group in groups)
metrics = ["terminal_eta_errors", "crest_eta_errors"] if focused else ["terminal_eta_errors"]
fig, axes = plt.subplots(len(metrics), len(GROUPS), figsize=(TEXT_WIDTH, 5.9 if focused else 2.6),
                         sharey="row", squeeze=False)
if focused:
    t = summary["tmax"]
    peak_times = [case["crest_t"] for case in source["cases_by_simulation_id"].values()]
    level = rf"${summary['rogue_threshold']:g}\,H_s$"
    fig.subplots_adjust(left=0.095, right=0.99, top=0.795, bottom=0.135, hspace=0.74, wspace=0.09)
    fig.text(0.095, 0.903, rf"A    Focused waves at $T = {t:g}$", fontsize=10.5, color=INK)
    fig.text(0.99, 0.903, f"{summary['rogue_by_tmax']}/{groups.size} reached {level} by this time",
             ha="right", color=INK_2, fontsize=8)
    fig.text(0.095, 0.49, "B    Highest valid M6 crest per case", fontsize=10.5, color=INK)
    fig.text(0.99, 0.49, rf"{summary['rogue_at_crest']}/{groups.size} reached {level}, "
             rf"$t_* = {min(peak_times):g}$ to ${max(peak_times):g}$",
             ha="right", color=INK_2, fontsize=8)
    if summary["first_invalid_t"] is not None:
        fig.text(0.095, 0.052, f"Shortened from T = {summary['original_tmax']:g} to keep all {groups.size} cases. "
                 f"M6 first exceeds the {summary['drift_limit']:g} energy drift limit at t = {summary['first_invalid_t']:g}.",
                 fontsize=7.6, color=INK_2)
    fig.text(0.095, 0.024, "B compares every method at the same M6 crest time for each case, before any loss of reference validity.",
             fontsize=7.6, color=INK_2)
else:
    fig.subplots_adjust(left=0.085, right=0.99, top=0.76, bottom=0.1, wspace=0.08)
for row, metric in enumerate(metrics):
    classical = {str(i): np.asarray(orders[str(i)][metric], dtype=float) for i in range(1, 6) if str(i) in orders}
    model = np.asarray(hero[metric], dtype=float)
    for ax, group in zip(axes[row], GROUPS, strict=True):
        members = np.flatnonzero(groups == group)
        members = members[np.argsort(classical["3"][members])]
        position = np.arange(members.size)
        for order, errors in classical.items():
            ax.plot(position, errors[members], "o-", color=colors[int(order)-1], ms=3, lw=0.8, label=f"$M = {order}$")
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
    time_label = "t_*" if row else f"{summary.get('tmax', 200):g}"
    axes[row, 0].set_ylabel(rf"$e_\theta({time_label})$")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper left", ncol=len(labels), bbox_to_anchor=(0.075, 1.0))
out = Path(__file__).resolve().parent / f"{family}-errors"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
