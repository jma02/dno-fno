"""Preview the Stokes Hamiltonian panel using the 1,024 saved test trajectories."""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "final-paper-plots-chenliu"), str(ROOT)]
from scripts.held_out_figures import DATA, TAG  # noqa: E402

style = import_module("style")
paper = import_module("comparisons")
fig, ax = style.plt.subplots(figsize=(11.6, 6.8))
fig.subplots_adjust(left=0.112, right=0.796, top=0.802, bottom=0.17)
fig.text(0.046, 0.929, "Hamiltonian drift in 1,024 Stokes wave simulations", fontsize=21, weight="bold")
paper.log_axis(ax)
ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
ax.set(xlim=(0, 200), xticks=(0, 50, 100, 150, 200), xlabel="Time $t$",
       ylabel=r"Mean relative drift $|H(t)-H(0)|\,/\,H(0)$")
ax.grid(axis="y", color=style.LIGHT, lw=0.65, alpha=0.65)
ax.set_axisbelow(True)
ax.margins(y=0.06)

methods = [(str(m), color) for m, color in enumerate(paper.CS_GREENS, 1)]
methods.extend([("reference", paper.DRIFT_REFERENCE), (TAG, style.BLUE)])
with np.load(DATA / "test_panel_s004_1024_T200/stokes_histories.npz") as data:
    times = data["times"][1:]
    for method, color in methods:
        key = f"stokes_{method}"
        drift = np.abs(data[f"{key}_energy"][1:])
        # Use one fixed set of complete trajectories per method across all times.
        valid = np.isfinite(drift).all(axis=0) & data.get(f"{key}_valid", True)
        mean = drift[:, valid].mean(axis=1)
        label = r"$G_\theta$" if method == TAG else "M6" if method == "reference" else f"M{method}"
        ax.plot(times, mean, color=color, lw=3.2 if method == TAG else 1.85,
                ls="--" if method == "reference" else "-", solid_capstyle="butt",
                path_effects=paper.HALO if method == TAG else [])
        mantissa, exponent = f"{mean[-1]:.2e}".split("e")
        ax.annotate(label, (times[-1], mean[-1]), xytext=(14, 0), textcoords="offset points",
                    color=color if method == TAG else style.GRAY, va="center", fontsize=14, weight="bold",
                    arrowprops=dict(arrowstyle="-", color=color, lw=1.2, shrinkA=2, shrinkB=0))
        ax.annotate(rf"${mantissa}\times 10^{{{int(exponent)}}}$", (times[-1], mean[-1]),
                    xytext=(48, 0), textcoords="offset points", va="center", fontsize=13,
                    color=style.BLUE if method == TAG else style.GRAY)
        print(label, valid.sum(), mean[-1])

series = tuple(Line2D([], [], color=c) for c in paper.CS_GREENS)
fig.legend([series, Line2D([], [], color=style.BLUE, lw=3.2), Line2D([], [], color=paper.DRIFT_REFERENCE, ls="--")],
           ["Craig–Sulem series (M1–M5)", r"Learned surrogate $G_\theta$", "Reference (M6)"],
           handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="upper left",
           bbox_to_anchor=(0.034, 0.911), ncol=3, fontsize=14)
fig.text(0.046, 0.037, "M1 uses the 1,020 trajectories that completed the simulation. All other curves use 1,024.",
         color=style.GRAY, fontsize=12)
style.save(fig, str(Path(__file__).resolve().with_suffix("")))
