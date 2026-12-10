"""Per-direction RMS slope of the JONSWAP/TMA seas in the old dataset (H_s and relative-height laws, k_p H_s / 2 <= 0.08)
and the new one (s ~ U[0.02, 0.06] in every group), measured on frame 0 of every simulation.

s = std(eta_x) sqrt(max(r, 1 - r)), with r the group's right-moving energy fraction: the slope one direction carries,
which is the variable the new law draws. Split by direction, one-way (r = 0 or 1) and two-way (r = 1/2).

    uv run --no-sync temp-paper-plots/jonswap_dataset_laws.py
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final-paper-plots"))
from style import BLUE, GRID, MUTED, TEXT_WIDTH, plt  # noqa: E402

DATASETS = (("old", ROOT / "outputs/paper_dataset_stokes_steep_20261104/arrays"),
            ("new", ROOT / "outputs/paper_dataset_jonswap_slope_20261114/arrays"))
LAW = (0.02, 0.06)

slopes, two_way = {}, {}
for name, path in DATASETS:
    rows = np.flatnonzero((np.load(path / "family_id.npy") == 4) & (np.load(path / "frame_index.npy") == 0))
    eta = np.asarray(np.load(path / "eta.npy", mmap_mode="r")[rows], dtype=np.float64)
    length = 2 * np.pi
    k = 2 * np.pi * np.fft.rfftfreq(eta.shape[-1], d=length / eta.shape[-1])
    eta_x = np.fft.irfft(1j * k * np.fft.rfft(eta), n=eta.shape[-1])
    groups = np.load(path / "parameter_group_id.npy")[rows]
    two_way[name] = np.char.endswith(groups.astype(str), "right_0p5")
    slopes[name] = eta_x.std(axis=-1) * np.where(two_way[name], np.sqrt(0.5), 1.0)
    for label, mask in (("all", slice(None)), ("one-way", ~two_way[name]), ("two-way", two_way[name])):
        s = slopes[name][mask]
        print(f"{name} {label}: {s.size} seas, median {np.median(s):.4f}, below 0.02 {np.mean(s < 0.02):.3f}, "
              f"above 0.06 {np.mean(s > 0.06):.3f}")

bins = np.arange(0, 0.0801, 0.0025)
fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2), sharey=True)
fig.subplots_adjust(left=0.08, right=0.985, top=0.78, bottom=0.2, wspace=0.14)
for ax, (title, pick) in zip(axes, (("One-way seas", False), ("Two-way seas", True)), strict=True):
    ax.axvspan(*LAW, color=GRID, alpha=0.6, lw=0, zorder=0)
    for name, color in (("old", MUTED), ("new", BLUE)):
        s = slopes[name][two_way[name] == pick]
        ax.hist(np.clip(s, None, bins[-1]), bins=bins, weights=np.full(s.size, 1 / s.size), histtype="step",
                color=color, lw=1.3)
        ax.axvline(np.median(s), color=color, ls=(0, (3, 2)), lw=0.9)
    ax.set_title(title, loc="left", pad=3)
    ax.set_xlim(bins[0], bins[-1])
    ax.set_xlabel(r"per-direction slope $s$ at $t = 0$")
axes[0].set_ylabel("fraction of seas per bin")
fig.legend(handles=[Line2D([], [], color=MUTED, lw=1.3, label=r"old: $H_s$ drawn, $k_p H_s / 2 \leq 0.08$"),
                    Line2D([], [], color=BLUE, lw=1.3, label=r"new: $s \sim U[0.02, 0.06]$"),
                    Line2D([], [], color=MUTED, ls=(0, (3, 2)), lw=0.9, label="median"),
                    Rectangle((0, 0), 1, 1, color=GRID, alpha=0.6, lw=0, label="range of the new law")],
           loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.995))
out = Path(__file__).resolve().parent / "jonswap-dataset-laws"
for extension in ("pdf", "png"):
    fig.savefig(out.with_suffix(f".{extension}"))
