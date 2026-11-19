"""Uneven and changing modal content of water-wave states, the motivation for the mode-balancing penalty.

Left: share of the quadratic energy H_2 in the carrier and the two sidebands of a Benjamin-Feir reference simulation
(the panel case whose sidebands grow most). Right: for 2,000 training states per family, each mode's share of the
data loss weight |q_k|^2 / sum_j |q_j|^2, over the modes the mode-balancing penalty counts as active (S_k >= 1e-4 S_max).

    uv run --no-sync final-paper-plots/mode_imbalance.py
"""
from pathlib import Path

import numpy as np

from style import AQUA, BLUE, GRID, INK_2, ORANGE, TEXT_WIDTH, VIOLET, plt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "outputs/paper_dataset_jonswap_slope_20261114/arrays"
REFERENCE = ROOT / "outputs/jonswap_slope_panel_20261114/reference_four_T200/benjamin_feir_trajs.npz"
FAMILIES = ((1, "Stokes", BLUE), (2, "Tanaka", ORANGE), (3, "Benjamin–Feir", AQUA), (4, "JONSWAP/TMA", VIOLET))
K = np.arange(1, 129)

with np.load(REFERENCE) as saved:
    times, depth = saved["times"], np.minimum(saved["depths"], 5)
    eta_hat = np.fft.rfft(saved["truth_eta"])[..., 1:129]
    xi_hat = np.fft.rfft(saved["truth_xi"])[..., 1:129]
energy = 0.5 * (np.abs(eta_hat) ** 2 + K * np.tanh(depth[:, None] * K) * np.abs(xi_hat) ** 2)
share = energy / energy.sum(-1, keepdims=True)
# At t = 0 the carrier is the strongest mode and the two sidebands (offset 1 or 2) the next two.
order = np.argsort(share[0], axis=-1)[:, ::-1]
cases, carrier = np.arange(share.shape[1]), order[:, 0]
sidebands = share[:, cases, order[:, 1]] + share[:, cases, order[:, 2]]
print(f"sidebands at t=0: {100 * sidebands[0].min():.2f}-{100 * sidebands[0].max():.2f}%, "
      f"peak over t: median {100 * np.median(sidebands.max(0)):.1f}%, max {100 * sidebands.max():.1f}%; "
      f"carrier minimum {100 * share[:, cases, carrier].min():.1f}%")
case = int(sidebands.max(0).argmax())

rng = np.random.default_rng(0)
family_id, split = np.load(DATASET / "family_id.npy"), np.load(DATASET / "dataset_split.npy")
weights = {}
for family, title, _ in FAMILIES:
    rows = np.sort(rng.choice(np.flatnonzero((family_id == family) & (split == "train")), 2000, replace=False))
    q_hat = np.fft.rfft(np.load(DATASET / "gxi.npy", mmap_mode="r")[rows].astype(np.float64))[:, 1:129]
    e_hat = np.fft.rfft(np.load(DATASET / "eta.npy", mmap_mode="r")[rows].astype(np.float64))[:, 1:129]
    h = np.minimum(np.load(DATASET / "depth.npy")[rows].astype(np.float64), 5)[:, None]
    scale = np.abs(q_hat) ** 2 + K * np.tanh(h * K) * np.abs(e_hat) ** 2
    active = scale >= 1e-4 * scale.max(-1, keepdims=True)
    data_weight = np.abs(q_hat) ** 2 / (np.abs(q_hat) ** 2).sum(-1, keepdims=True)
    weights[title] = data_weight[active]
    print(f"{title}: active modes median {np.median(active.sum(-1)):.0f}, strongest mode's data weight median "
          f"{100 * np.median(data_weight.max(-1)):.0f}%, active modes under 1%: {100 * np.mean(weights[title] < 1e-2):.0f}%")

fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2))
fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.2, wspace=0.28)
left.plot(times, 100 * share[:, case, carrier[case]], color=INK_2, label="carrier")
left.plot(times, 100 * sidebands[:, case], color=BLUE, label="both sidebands")
left.set(xlim=(0, times[-1]), yscale="log", xlabel="$t$")
left.set_title(r"Benjamin–Feir: share of $H_2$ (%)", loc="left", pad=3)
left.set_yticks([1, 10, 100], ["1", "10", "100"])
left.legend(loc="center left", bbox_to_anchor=(0.02, 0.55), handlelength=1.8)
for _, title, color in FAMILIES:
    values = np.sort(weights[title])
    right.plot(values, np.arange(1, values.size + 1) / values.size, color=color, label=title)
right.axvline(1e-2, color=GRID, lw=0.8, zorder=0)
right.set(xscale="log", xlim=(1e-7, 1), ylim=(0, 1), xlabel="share of the data loss")
right.set_title("Fraction of active modes at or below this share", loc="left", pad=3)
right.legend(loc="upper left", handlelength=1.5, fontsize=6.5)
for extension in ("pdf", "png"):
    fig.savefig(Path(__file__).resolve().parent / f"mode_imbalance.{extension}")
