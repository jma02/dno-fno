"""Uneven and changing modal content of water-wave states, the motivation for the mode-balancing penalty.

Left: share of the quadratic energy H_2 in the carrier and the two sidebands of a Benjamin-Feir reference simulation
(the panel case whose sidebands grow most). Right: the weight each mode of that simulation's initial state gets in the
data loss, |q_k|^2 / sum_j |q_j|^2, and in the mode-balancing penalty, w_k / sum_j w_j. Also prints, for 2,000 training
states per family, how many active modes (S_k >= 1e-4 S_max) get under 1% of the data loss weight.

    uv run --no-sync final-paper-plots/mode_imbalance.py
"""
from pathlib import Path

import numpy as np

from style import BLUE, INK_2, MUTED, TEXT_WIDTH, plt

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "outputs/paper_dataset_jonswap_slope_20261114/arrays"
REFERENCE = ROOT / "outputs/jonswap_slope_panel_20261114/reference_four_T200/benjamin_feir_trajs.npz"
FAMILIES = ((1, "Stokes"), (2, "Tanaka"), (3, "Benjamin–Feir"), (4, "JONSWAP/TMA"))
K = np.arange(1, 129)

with np.load(REFERENCE) as saved:
    times, depth = saved["times"], np.minimum(saved["depths"], 5)
    eta_hat = np.fft.rfft(saved["truth_eta"])[..., 1:129]
    xi_hat = np.fft.rfft(saved["truth_xi"])[..., 1:129]
    q_hat = np.fft.rfft(saved["truth_gxi"][0])[:, 1:129]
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
state_scale = np.abs(q_hat[case]) ** 2 + K * np.tanh(depth[case] * K) * np.abs(eta_hat[0, case]) ** 2
activity = state_scale / (state_scale + 1e-4 * state_scale.max())
shown = np.flatnonzero(activity > 0.05)
state_data_weight = np.abs(q_hat[case, shown]) ** 2 / np.sum(np.abs(q_hat[case]) ** 2)
balanced_weight = activity[shown] / activity.sum()

rng = np.random.default_rng(0)
family_id, split = np.load(DATASET / "family_id.npy"), np.load(DATASET / "dataset_split.npy")
for family, title in FAMILIES:
    rows = np.sort(rng.choice(np.flatnonzero((family_id == family) & (split == "train")), 2000, replace=False))
    q_hat = np.fft.rfft(np.load(DATASET / "gxi.npy", mmap_mode="r")[rows].astype(np.float64))[:, 1:129]
    e_hat = np.fft.rfft(np.load(DATASET / "eta.npy", mmap_mode="r")[rows].astype(np.float64))[:, 1:129]
    h = np.minimum(np.load(DATASET / "depth.npy")[rows].astype(np.float64), 5)[:, None]
    scale = np.abs(q_hat) ** 2 + K * np.tanh(h * K) * np.abs(e_hat) ** 2
    active = scale >= 1e-4 * scale.max(-1, keepdims=True)
    data_weight = np.abs(q_hat) ** 2 / (np.abs(q_hat) ** 2).sum(-1, keepdims=True)
    print(f"{title}: active modes median {np.median(active.sum(-1)):.0f}, strongest mode's data weight median "
          f"{100 * np.median(data_weight.max(-1)):.0f}%, active modes under 1%: {100 * np.mean(data_weight[active] < 1e-2):.0f}%")

fig, (left, right) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.2))
fig.subplots_adjust(left=0.08, right=0.985, top=0.86, bottom=0.2, wspace=0.28)
left.plot(times, 100 * share[:, case, carrier[case]], color=INK_2, label="carrier")
left.plot(times, 100 * sidebands[:, case], color=BLUE, label="both sidebands")
left.set(xlim=(0, times[-1]), yscale="log", xlabel="$t$")
left.set_title(r"Benjamin–Feir: share of $H_2$ (%)", loc="left", pad=3)
left.set_yticks([1, 10, 100], ["1", "10", "100"])
left.legend(loc="center left", bbox_to_anchor=(0.02, 0.55), handlelength=1.8)
slots = np.arange(shown.size)
right.bar(slots - 0.2, 100 * state_data_weight, width=0.38, color=MUTED, label=r"data loss $\mathcal{L}_{L^2}$")
right.bar(slots + 0.2, 100 * balanced_weight, width=0.38, color=BLUE, label=r"mode balancing $\mathcal{L}_{\mathrm{MB}}$")
right.set_xticks(slots, [str(k) for k in K[shown]])
right.set(yscale="log", ylim=(1e-3, 3e4), xlabel="Fourier mode $k$")
right.set_yticks([1e-2, 1, 100], ["0.01", "1", "100"])
right.set_title(r"Weight of each mode at $t = 0$ (%)", loc="left", pad=3)
right.legend(loc="upper right", handlelength=1.2, ncol=2, columnspacing=1.0)
print("modes", K[shown], "data %", (100 * state_data_weight).round(3), "MB %", (100 * balanced_weight).round(1))
for extension in ("pdf", "png"):
    fig.savefig(Path(__file__).resolve().parent / f"mode_imbalance.{extension}")
