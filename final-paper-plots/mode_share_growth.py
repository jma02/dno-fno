"""Change from t = 0 to t = 200 of each Fourier mode's share of the quadratic energy H_2 in two reference simulations,
where modes that start with under 1% end with several percent.

Benjamin-Feir case 8 and the shallow JONSWAP/TMA case 23 of the panel. Also prints, for every family, the share of
energy that moves between modes by t = 200 and how many simulations have a mode going from under 1% to 5% or more.

    uv run --no-sync final-paper-plots/mode_share_growth.py
"""
from pathlib import Path

import numpy as np

from style import BLUE, GRID, INK_2, MUTED, TEXT_WIDTH, plt

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "outputs/jonswap_slope_panel_20261114/reference_four_T200"
PANELS = (("benjamin_feir", 8, "Benjamin–Feir", 25), ("jonswap_tma", 23, "JONSWAP/TMA, shallow", 72))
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

fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.3), sharey=False)
fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.19, wspace=0.16)
for ax, (family, case, title, last) in zip(axes, PANELS, strict=True):
    share = shares(family)[[0, -1], case, :last]
    k = K[:last]
    grown = (share[0] < 1) & (share[1] >= 5)
    change = share[1] - share[0]
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.bar(k, change, width=0.8, color=np.where(change > 0, BLUE, MUTED))
    ax.text(0.98, 0.97, "\n".join(f"$k = {k[m]}$: {share[0, m]:.2g}% → {share[1, m]:.2g}%" for m in np.flatnonzero(grown)),
            transform=ax.transAxes, ha="right", va="top", color=INK_2, fontsize=7, linespacing=1.4)
    ax.set(xlim=(0, last + 1), xlabel="Fourier mode $k$")
    ax.set_title(title, loc="left", pad=3)
axes[0].set_ylabel(r"$\Delta$ share of $H_2$, $t = 0 \to 200$ (pp)")

for extension in ("pdf", "png"):
    fig.savefig(Path(__file__).resolve().parent / f"mode_share_growth.{extension}")
