"""Plot changes in Fourier-mode weights between t = 0 and t = 200.

A mode's size is the mode-balancing scale S_k = |q_k|^2 + omega_k^2 |eta_k|^2 (depth clipped at 5), the amplitude of
|q_k|^2 over a wave period. |q_k|^2 itself passes through zero every period when a mode carries waves both ways, so its
snapshots at two times compare phases, not sizes.

The plots show, from the 32-case test panel, the Benjamin–Feir case and the shallow JONSWAP/TMA case whose grown mode
(from under 0.01 of the total to at least 0.05) ends with the largest share: Benjamin–Feir case 30, JONSWAP/TMA case 24.
For each family, print the weight redistributed across modes and the number
of simulations with a mode whose share grows from under 0.01 to at least 0.05.

    uv run --no-sync temp-paper-plots/mode_share_growth.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "final-paper-plots"))
from style import BLUE, GRID, INK_2, MUTED, TEXT_WIDTH, plt  # noqa: E402

REFERENCE = ROOT / "outputs/test_panel_x2_32_T200"
PANELS = (("benjamin_feir", 30, "Benjamin–Feir", 45), ("jonswap_tma", 24, "JONSWAP/TMA, shallow", 100))
K = np.arange(1, 129)


def endpoint_shares(family: str) -> np.ndarray:
    """Shares of S_k for modes 1–128 at the first and last M6 frames."""
    with np.load(REFERENCE / f"{family}_trajs.npz") as saved:
        q_hat = np.fft.rfft(saved["truth_gxi"][[0, -1]])[..., 1:129]
        eta_hat = np.fft.rfft(saved["truth_eta"][[0, -1]])[..., 1:129]
        depth = np.minimum(saved["depths"], 5)[None, :, None]
    scale = np.abs(q_hat) ** 2 + K * np.tanh(depth * K) * np.abs(eta_hat) ** 2
    return scale / scale.sum(-1, keepdims=True)


shares = {family: endpoint_shares(family) for family in ("stokes", "tanaka", "benjamin_feir", "jonswap_tma")}
for family, (first, last) in shares.items():
    moved = 0.5 * np.abs(last - first).sum(-1)
    grown = ((first < 0.01) & (last >= 0.05)).any(-1)
    print(f"{family}: weight moved by t=200 median {np.median(moved):.3f}, a mode from <0.01 to >=0.05: {grown.sum()}/32")

fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.3), sharey=False)
fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.19, wspace=0.16)
for ax, (family, case, title, last) in zip(axes, PANELS, strict=True):
    share = shares[family][:, case, :last]
    k = K[:last]
    grown = (share[0] < 0.01) & (share[1] >= 0.05)
    change = share[1] - share[0]
    ax.axhline(0, color=GRID, lw=0.6, zorder=0)
    ax.bar(k, change, width=0.8, color=np.where(change > 0, BLUE, MUTED))
    ax.text(0.98, 0.97, "\n".join(f"$k = {k[m]}$: {share[0, m]:.2g} → {share[1, m]:.2g}" for m in np.flatnonzero(grown)),
            transform=ax.transAxes, ha="right", va="top", color=INK_2, fontsize=7, linespacing=1.4)
    ax.set(xlim=(0, last + 1), xlabel="Fourier mode $k$")
    ax.set_title(title, loc="left", pad=3)
axes[0].set_ylabel(r"$\Delta$ share of $S_k$, $t = 0 \to 200$")

for extension in ("pdf", "png"):
    fig.savefig(Path(__file__).resolve().parent / f"mode_share_growth.{extension}")
