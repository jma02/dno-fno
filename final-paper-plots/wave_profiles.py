"""Example surface profiles from the four wave families of the paper dataset.

    uv run --no-sync final-paper-plots/wave_profiles.py
"""
from pathlib import Path

import numpy as np
from matplotlib.ticker import MaxNLocator

from style import BLUE, GRID, INK_2, TEXT_WIDTH, plt

ROOT = Path(__file__).resolve().parents[1]
ARRAYS = ROOT / "outputs/twoway_x2_dataset_20261124/arrays"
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

eta = np.load(ARRAYS / "eta.npy", mmap_mode="r")
depth = np.load(ARRAYS / "depth.npy", mmap_mode="r")
time = np.load(ARRAYS / "time.npy", mmap_mode="r")
x = np.load(ARRAYS / "x.npy")

fig, axes = plt.subplots(4, 2, figsize=(TEXT_WIDTH, 5.2), sharex=True)
fig.subplots_adjust(left=0.075, right=0.99, top=0.955, bottom=0.075, hspace=0.55, wspace=0.16)
for ax, (family, label, row) in zip(axes.flat, PANELS, strict=True):
    profile = np.asarray(eta[row], dtype=np.float64)
    h, t = float(depth[row]), float(time[row])
    details = [rf"$h = {h:.3g}$"]
    if family == "Stokes":
        details.insert(0, rf"$k = {np.abs(np.fft.rfft(profile))[1:].argmax() + 1}$")
    if label == "one steep crest":
        details.append(rf"$a/h = {profile.max() / h:.2f}$")
    if family in ("Benjamin–Feir", "JONSWAP/TMA"):
        details.append(rf"$t = {t:.3g}$")
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.fill_between(x, profile, profile.min() - 1, color=BLUE, alpha=0.10, lw=0)
    ax.plot(x, profile, color=BLUE)
    ax.set_title(f"{family}, {label}", loc="left", pad=3)
    ax.text(1, 1.0, ",  ".join(details), transform=ax.transAxes, ha="right", va="bottom", color=INK_2, fontsize=7.5)
    ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 5, 10]))
    span = profile.max() - profile.min()
    ax.set_ylim(profile.min() - 0.08 * span, profile.max() + 0.12 * span)
# The two Benjamin-Feir panels share a scale so the growth of the modulation is visible.
bf = axes[2]
low, high = min(a.get_ylim()[0] for a in bf), max(a.get_ylim()[1] for a in bf)
for a in bf:
    a.set_ylim(low, high)
for a in axes[:, 0]:
    a.set_ylabel(r"$\eta$", labelpad=2)
for a in axes[-1]:
    a.set_xlim(0, 2 * np.pi)
    a.set_xticks(np.linspace(0, 2 * np.pi, 5), [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    a.set_xlabel(r"$x$", labelpad=1)
out = Path(__file__).resolve().parent / "profiles" / "wave-profile-examples"
fig.savefig(out.with_suffix(".pdf"))
fig.savefig(out.with_suffix(".png"))
