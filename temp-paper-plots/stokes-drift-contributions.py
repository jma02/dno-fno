"""Decompose the mean absolute Hamiltonian drift on the 128 Stokes test cases."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "final-paper-plots"), str(ROOT)]
from style import BLUE, GRID, INK, INK_2, ORANGE, TEXT_WIDTH, VIOLET, plt  # noqa: E402

from scripts.held_out_figures import DATA, TAG  # noqa: E402

panel = DATA / "test_panel_s004_128_T200"
with np.load(panel / "stokes_histories.npz") as data:
    t = data["times"]
    drift = np.abs(data[f"stokes_{TAG}_energy"])
with np.load(panel / "stokes_trajs.npz") as data:
    ids = data["simulation_ids"]

# Fix the three largest terminal cases for the entire time series.
order = drift[-1].argsort()[::-1]
parts = np.vstack([drift[:, order[3:]].sum(axis=1), drift[:, order[:3]].T]) * 1e4 / len(ids)
total = parts.sum(axis=0)
peak = total.argmax()
jump = (parts[:, -1] - parts[:, -2]) / (total[-1] - total[-2])
pair = parts[1:3, -1].sum() / total[-1]
colors = ["#becbd3", BLUE, ORANGE, VIOLET]
labels = [f"Other {len(ids)-3} cases", *(f"{letter}    {i}" for letter, i in zip("ABC", ids[order[:3]], strict=True))]

fig, (ax, end) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 3.15), width_ratios=[2, 1], sharey=True)
fig.subplots_adjust(left=0.078, right=0.984, top=0.72, bottom=0.2, wspace=0.1)
fig.text(0.078, 0.925, "Hamiltonian drift in 128 Stokes wave rollouts", fontsize=12, weight="bold")
fig.text(0.078, 0.858, "A, B and C have the largest surrogate drifts at $t=200$. Each band shows its share of the 128-case mean.",
         color=INK_2)
for a in (ax, end):
    a.set_axisbelow(True)
    a.grid(axis="y", color=GRID, linewidth=0.5)
    a.set_xlabel("Time $t$", labelpad=1.5)
ax.set(xticks=np.arange(0, 201, 40), xlim=(0, 200), ylim=(0, 5), ylabel=r"Mean absolute relative drift ($\times 10^{-4}$)")
ax.stackplot(t, *parts, colors=colors, labels=labels)
ax.plot(t, total, color=INK, lw=0.65)
ax.plot(t[[peak, -1]], total[[peak, -1]], "o", color=INK, ms=3, clip_on=False)
ax.annotate(f"A contributes {parts[1, peak]/total[peak]:.1%} of the peak\nat $t={t[peak]:g}$.",
            (t[peak], total[peak]), xytext=(8, 4.76), va="top",
            arrowprops={"arrowstyle": "-", "color": INK_2, "lw": 0.7, "shrinkB": 4})
ax.text(8, 2.52, f"At $t=200$, A and B contribute\n{pair:.1%} of the mean drift.", va="center")

end.set(xticks=[0, 1], xticklabels=[f"{time:g}" for time in t[-2:]], xlim=(-0.65, 1.65))
end.spines["left"].set_visible(False)
end.tick_params(axis="y", left=False)
for j, color in enumerate(colors):
    end.bar([0, 1], parts[j, -2:], bottom=parts[:j, -2:].sum(axis=0), color=color, width=0.6)
for j, level in enumerate(total[-2:]):
    end.text(j, level + 0.1, f"{level:.2f}", ha="center", bbox={"fc": "white", "ec": "none", "pad": 0.5})
end.text(0.5, 4.76, f"B and C explain {jump[2:].sum():.2%}\nof the last increase\n({jump[2]:.2%} and {jump[3]:.2%}).",
         ha="center", va="top", bbox={"fc": "white", "ec": "none", "pad": 1.5})
fig.legend(*ax.get_legend_handles_labels(), ncol=4, loc="upper left", bbox_to_anchor=(0.068, 0.835),
           handlelength=1.3, handletextpad=0.5, columnspacing=2.7, fontsize=8.5)
for ext in (".pdf", ".png"):
    fig.savefig(Path(__file__).with_suffix(ext))
