"""Share of the quadratic energy H_2 in each Fourier mode at t = 0 and t = 200 in two reference simulations, where modes
that start with under 1% end with several percent.

Benjamin-Feir case 8 and the shallow JONSWAP/TMA case 23 of the panel. Also prints, for every family, the share of
energy that moves between modes by t = 200 and how many simulations have a mode going from under 1% to 5% or more.

    uv run --no-sync final-paper-plots/mode_share_growth.py
"""
from pathlib import Path

import numpy as np

from style import AXIS, BLUE, INK_2, ORANGE, TEXT_WIDTH, plt

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "outputs/jonswap_slope_panel_20261114/reference_four_T200"
PANELS = (("benjamin_feir", 8, "Benjamin–Feir", 40), ("jonswap_tma", 23, "JONSWAP/TMA, shallow", 72))
K = np.arange(1, 129)


def shares(family: str) -> np.ndarray:
    """Share (%) of H_2 in modes 1-128, [frame, case, mode]."""
    with np.load(REFERENCE / f"{family}_trajs.npz") as saved:
        eta_hat = np.fft.rfft(saved["truth_eta"])[..., 1:129]
        xi_hat = np.fft.rfft(saved["truth_xi"])[..., 1:129]
        depth = np.minimum(saved["depths"], 5)[None, :, None]
    energy = np.abs(eta_hat) ** 2 + K * np.tanh(depth * K) * np.abs(xi_hat) ** 2
    return 100 * energy / energy.sum(-1, keepdims=True)


for family in ("stokes", "tanaka", "benjamin_feir", "jonswap_tma"):
    share = shares(family)
    moved = 0.5 * np.abs(share[-1] - share[0]).sum(-1)
    grown = ((share[0] < 1) & (share[-1] >= 5)).any(-1)
    print(f"{family}: energy moved by t=200 median {np.median(moved):.1f}%, a mode from <1% to >=5%: {grown.sum()}/32")

fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.3), sharey=True)
fig.subplots_adjust(left=0.08, right=0.985, top=0.8, bottom=0.19, wspace=0.08)
for ax, (family, case, title, last) in zip(axes, PANELS, strict=True):
    share = shares(family)[[0, -1], case, :last]
    k = K[:last]
    grown = (share[0] < 1) & (share[1] >= 5)
    for mask, color, size, alpha in ((~grown, AXIS, 8, 1.0), (grown, ORANGE, 16, 1.0)):
        ax.vlines(k[mask], share.min(0)[mask], share.max(0)[mask], color=color, lw=0.7 if color == AXIS else 1.2, zorder=1)
        ax.scatter(k[mask], share[0, mask], s=size, facecolors="white", edgecolors=INK_2 if color == AXIS else color,
                   linewidths=0.8, zorder=2, alpha=alpha)
        ax.scatter(k[mask], share[1, mask], s=size, color=BLUE if color == AXIS else color, zorder=3, alpha=alpha)
    ax.text(0.98, 0.97, "\n".join(f"$k = {k[m]}$: {share[0, m]:.2g}% → {share[1, m]:.2g}%" for m in np.flatnonzero(grown)),
            transform=ax.transAxes, ha="right", va="top", color=INK_2, fontsize=7, linespacing=1.4)
    ax.set(yscale="log", ylim=(1e-3, 3000), xlim=(0, last + 1), xlabel="Fourier mode $k$")
    ax.set_yticks([1e-2, 1, 100], ["0.01", "1", "100"])
    ax.set_title(title, loc="left", pad=3)
axes[0].set_ylabel(r"share of $H_2$ (%)")
fig.legend(handles=[plt.Line2D([], [], ls="none", marker="o", mfc="white", mec=INK_2, ms=3.5, label="$t = 0$"),
                    plt.Line2D([], [], ls="none", marker="o", color=BLUE, ms=3.5, label="$t = 200$"),
                    plt.Line2D([], [], ls="none", marker="o", color=ORANGE, ms=4.5,
                               label=r"modes from under $1\%$ to $5\%$ or more")],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995))
for extension in ("pdf", "png"):
    fig.savefig(Path(__file__).resolve().parent / f"mode_share_growth.{extension}")
