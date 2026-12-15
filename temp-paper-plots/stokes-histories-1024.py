"""Preview Stokes surface error and Hamiltonian drift using the 1,024 saved test trajectories."""
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "final-paper-plots-chenliu"), str(ROOT)]
from scripts.held_out_figures import DATA, TAG  # noqa: E402

style = import_module("style")
paper = import_module("comparisons")
out = Path(__file__).resolve().parent
with np.load(DATA / "test_panel_s004_1024_T200/stokes_histories.npz") as archive:
    data = dict(archive)
times = data["times"][1:]
series = tuple(Line2D([], [], color=c) for c in paper.CS_GREENS)

with PdfPages(out / "stokes-histories-1024.pdf", metadata={"CreationDate": None}) as pdf:
    for name, suffix, title, ylabel in (
        ("hamiltonian", "_energy", "Hamiltonian drift", r"Mean relative drift $|H(t)-H(0)|\,/\,H(0)$"),
        ("error-vs-time", "", "Surface error", r"Mean relative $L^2$ error in $\eta$"),
    ):
        fig, ax = style.plt.subplots(figsize=(11.6, 6.8))
        fig.subplots_adjust(left=0.112, right=0.796, top=0.802, bottom=0.17)
        fig.text(0.046, 0.929, f"{title} in 1,024 Stokes wave simulations", fontsize=21, weight="bold")
        paper.log_axis(ax)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=9))
        ax.set(xlim=(0, 200), xticks=(0, 50, 100, 150, 200), xlabel="Time $t$", ylabel=ylabel)
        ax.grid(axis="y", color=style.LIGHT, lw=0.65, alpha=0.65)
        ax.set_axisbelow(True)
        ax.margins(y=0.06)

        methods = [(str(m), color) for m, color in enumerate(paper.CS_GREENS, 1)]
        handles = [series, Line2D([], [], color=style.BLUE, lw=3.2)]
        legend = ["Craig–Sulem series (M1–M5)", r"Learned surrogate $G_\theta$"]
        if suffix:
            methods.append(("reference", paper.DRIFT_REFERENCE))
            handles.append(Line2D([], [], color=paper.DRIFT_REFERENCE, ls="--"))
            legend.append("Reference (M6)")
        methods.append((TAG, style.BLUE))
        labels = []
        for method, color in methods:
            key = f"stokes_{method}"
            values = np.abs(data[f"{key}{suffix}"][1:])
            # Use one fixed set of complete trajectories per method across all times.
            valid = np.isfinite(values).all(axis=0) & data.get(f"{key}_valid", True)
            mean = values[:, valid].mean(axis=1)
            label = r"$G_\theta$" if method == TAG else "M6" if method == "reference" else f"M{method}"
            ax.plot(times, mean, color=color, lw=3.2 if method == TAG else 1.85,
                    ls="--" if method == "reference" else "-", solid_capstyle="butt",
                    path_effects=paper.HALO if method == TAG else [])
            labels.append((mean[-1], label, color))
            print(name, label, valid.sum(), mean[-1])

        # Spread the three neighboring surface errors around the M3 endpoint.
        offsets = {} if suffix else {"M2": 12, r"$G_\theta$": -15}
        for value, label, color in labels:
            mantissa, exponent = f"{value:.2e}".split("e")
            number = rf"${mantissa}\times 10^{{{int(exponent)}}}$" if int(exponent) else f"${mantissa}$"
            offset = offsets.get(label, 0)
            ink = color if color == style.BLUE else style.GRAY
            ax.annotate(label, (times[-1], value), xytext=(14, offset), textcoords="offset points",
                        color=ink, va="center", fontsize=14, weight="bold",
                        arrowprops=dict(arrowstyle="-", color=color, lw=1.2, shrinkA=2, shrinkB=0))
            ax.annotate(number, (times[-1], value), xytext=(48, offset), textcoords="offset points",
                        va="center", fontsize=13, color=ink)
        fig.legend(handles, legend, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc="upper left",
                   bbox_to_anchor=(0.034, 0.911), ncol=len(handles), fontsize=14)
        fig.text(0.046, 0.037, "M1 uses the 1,020 trajectories that completed the simulation. All other curves use 1,024.",
                 color=style.GRAY, fontsize=12)
        style.save(fig, str(out / f"stokes-{name}-1024"))
        pdf.savefig(fig)
