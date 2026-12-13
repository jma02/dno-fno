"""Matplotlib settings adapted from ChenLiu-1996/figures4papers, scientific-figure-making."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
DATA = ROOT / "outputs"
PANEL = DATA / "test_panel_s004_32_T200"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"),
            ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP/TMA"))
WIDTH = 12.8
BLUE, SKY, TEAL, RED = "#0F4D92", "#3775BA", "#42949E", "#B64342"
INK, GRAY, LIGHT = "#272727", "#4D4D4D", "#CFCECE"
GREEN = "#DDF3DE"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 16, "mathtext.fontset": "custom", "mathtext.rm": "sans",
    "mathtext.cal": "sans:italic", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 2,
    "axes.titlesize": 18, "axes.titleweight": "bold", "axes.titlepad": 9,
    "axes.labelsize": 17, "axes.labelpad": 6, "axes.unicode_minus": True,
    "xtick.color": INK, "ytick.color": INK, "xtick.major.size": 5, "ytick.major.size": 5,
    "xtick.major.width": 1.6, "ytick.major.width": 1.6, "xtick.major.pad": 5, "ytick.major.pad": 5,
    "xtick.labelsize": 14, "ytick.labelsize": 14,
    "lines.linewidth": 2.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.fontsize": 15, "legend.handletextpad": 0.65,
    "legend.columnspacing": 1.5, "legend.handlelength": 2.2,
    "figure.facecolor": "white", "savefig.dpi": 300, "pdf.fonttype": 42, "svg.fonttype": "none",
})


def panel_title(ax: Axes, letter: str, title: str, size: int = 18) -> None:
    ax.set_title(f"({letter})  {title}", loc="left", fontsize=size)


def scientific(value: float) -> str:
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"{mantissa}\times 10^{{{int(exponent)}}}"


def save(fig: Figure, stem: str) -> None:
    path = OUT / stem
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(path.with_suffix(".png"))
    plt.close(fig)
    print(stem, flush=True)
