"""Typography and line colors for the manuscript's loss illustrations."""

import matplotlib as mpl

INK = "#293846"
BLUE = "#28679a"
ORANGE = "#b85320"


def set_paper_style() -> None:
    """Set sizes for figures printed at the manuscript width of 6.5 inches."""
    mpl.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": "#8a8f94", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
        "xtick.color": "#52514e", "ytick.color": "#52514e", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "ytick.minor.size": 1.5, "ytick.minor.width": 0.4,
        "grid.color": "#e6e8ea", "grid.linewidth": 0.5, "lines.linewidth": 1.5, "legend.frameon": False,
        "legend.handlelength": 1.8, "legend.columnspacing": 1.2,
    })
