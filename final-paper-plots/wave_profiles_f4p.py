"""Example surface profiles from the four wave families of the paper dataset (Figure 2), in the figures4papers style
(https://github.com/ChenLiu-1996/figures4papers): Arial text and math, black axes, palette blue.

    uv run --no-sync final-paper-plots/wave_profiles_f4p.py

The eight panels are rows of outputs/twoway_x2_dataset_20261124/arrays. When that folder exists, the rows are read
from it and cached in profiles/wave-profile-examples-data.npz; otherwise the figure is drawn from the cache.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dno-fno-mpl")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ARRAYS = ROOT / "outputs/twoway_x2_dataset_20261124/arrays"
CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "profiles" / "wave-profile-examples-data.npz"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "profiles" / "wave-profile-examples"

TEXT_WIDTH = 6.5  # inches, the PRIMEarxiv text width
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "neutral": "#CFCECE", "ink": "#272727",
           "gray": "#4D4D4D"}

# Dataset rows: the steepest deep and finite-depth Stokes waves with the lowest carrier mode of their group; the
# steepest single Tanaka crest (largest max(eta) / h at t = 0), and the three-crest case (main_m3_q1) whose crests have
# disjoint supports and the most nearly equal heights; the Benjamin-Feir simulation with the largest growth of max|eta|
# from its first to its last frame (n_c = 17, delta_n = 3), at both frames; and frame 100 of the JONSWAP/TMA
# simulations whose initial RMS slope is closest to the median of their group (finite and deep regimes, gamma = 3.3,
# half right-moving).
PANELS = (
    ("Stokes", "deep water", 3597666),
    ("Stokes", "finite depth", 441223),
    ("Tanaka", "one steep crest", 4319400),
    ("Tanaka", "three crests", 19088800),
    ("Benjamin–Feir", "initial state", 9801400),
    ("Benjamin–Feir", "modulated", 9801599),
    ("JONSWAP/TMA", "finite depth", 13394700),
    ("JONSWAP/TMA", "deep water", 14294300),
)


def apply_publication_style():
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        # math in Arial too, so no text in the figure is serif
        "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial", "mathtext.fallback": "stixsans",
        "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 10,
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.9, "axes.edgecolor": "black", "axes.labelcolor": "black", "axes.titlecolor": "black",
        "xtick.color": "black", "ytick.color": "black", "xtick.major.size": 3, "ytick.major.size": 3,
        "xtick.major.width": 0.9, "ytick.major.width": 0.9, "axes.formatter.use_mathtext": False,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "legend.frameon": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300, "figure.facecolor": "white",
    })


def load_profiles():
    if ARRAYS.is_dir():
        eta = np.load(ARRAYS / "eta.npy", mmap_mode="r")
        depth = np.load(ARRAYS / "depth.npy", mmap_mode="r")
        time = np.load(ARRAYS / "time.npy", mmap_mode="r")
        rows = [row for *_, row in PANELS]
        data = {"x": np.load(ARRAYS / "x.npy").astype(np.float64),
                "eta": np.stack([np.asarray(eta[r], dtype=np.float64) for r in rows]),
                "depth": np.array([float(depth[r]) for r in rows]), "time": np.array([float(time[r]) for r in rows]),
                "provenance": json.dumps({"source": f"{ARRAYS.relative_to(ROOT)}", "rows": rows})}
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        np.savez(CACHE, **data)
        return data
    with np.load(CACHE) as z:
        return {k: z[k] for k in z.files}


def finalize_figure(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"), dpi=300)
    plt.close(fig)


def main():
    apply_publication_style()
    data = load_profiles()
    x = data["x"]
    fig, axes = plt.subplots(4, 2, figsize=(TEXT_WIDTH, 5.2), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.982, top=0.95, bottom=0.08, hspace=0.62, wspace=0.17)
    for i, (ax, (family, label, _)) in enumerate(zip(axes.flat, PANELS, strict=True)):
        profile = data["eta"][i]
        h, t = float(data["depth"][i]), float(data["time"][i])
        details = [rf"$h\,=\,{h:.3g}$"]
        if family == "Stokes":
            details.insert(0, rf"$k\,=\,{np.abs(np.fft.rfft(profile))[1:].argmax() + 1}$")
        if label == "one steep crest":
            details.append(rf"$a/h\,=\,{profile.max() / h:.2f}$")
        if family in ("Benjamin–Feir", "JONSWAP/TMA"):
            details.append(rf"$t\,=\,{t:.3g}$")
        ax.axhline(0, color=PALETTE["neutral"], lw=0.8, zorder=0)
        ax.fill_between(x, profile, profile.min() - 1, color=PALETTE["blue_secondary"], alpha=0.12, lw=0)
        ax.plot(x, profile, color=PALETTE["blue_main"], lw=1.3)
        title = ax.text(0, 1.04, family, transform=ax.transAxes, ha="left", va="baseline", fontweight="bold",
                        fontsize=9)
        ax.annotate(f", {label}", xy=(1, 0), xycoords=title, ha="left", va="bottom", fontsize=9)
        ax.text(1, 1.04, ",  ".join(details), transform=ax.transAxes, ha="right", va="baseline",
                color=PALETTE["gray"], fontsize=8)
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
        span = profile.max() - profile.min()
        ax.set_ylim(profile.min() - 0.08 * span, profile.max() + 0.12 * span)
        ax.tick_params(direction="out", pad=2)
    # The two Benjamin-Feir panels share a scale so the growth of the modulation is visible.
    bf = axes[2]
    low, high = min(a.get_ylim()[0] for a in bf), max(a.get_ylim()[1] for a in bf)
    for a in bf:
        a.set_ylim(low, high)
    for a in axes[:, 0]:
        a.set_ylabel(r"$\eta$", rotation=0, va="center")
    fig.align_ylabels(axes[:, 0])
    for a in axes[-1]:
        a.set_xlim(0, 2 * np.pi)
        a.set_xticks(np.linspace(0, 2 * np.pi, 5), ["0", "π/2", "π", "3π/2", "2π"])
        a.set_xlabel(r"$x$", labelpad=1)
    finalize_figure(fig, OUT)


if __name__ == "__main__":
    main()
