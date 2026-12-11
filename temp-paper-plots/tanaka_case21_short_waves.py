"""Case 21: growth of short waves and the last finite NN surface, aligned to the initial crest."""
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path[:0] = [str(ROOT), str(ROOT / "final-paper-plots")]
from scripts.analyze_rollout_translation_decomposition import optimal_displacement, periodic_shift  # noqa: E402
from style import BLUE, GRID, INK_2, plt  # noqa: E402

panel = ROOT / "outputs/test_panel_s004_32_T1000"
with np.load(panel / "model/tanaka_trajs.npz") as m, np.load(panel / "reference/tanaka_trajs.npz") as r:
    times = m["times"]
    nn, m6 = m["eta"][:, 21], r["truth_eta"][:, 21]
    assert m["simulation_ids"][21] == r["simulation_ids"][21] == 9643650
last = np.flatnonzero(~np.isfinite(nn).all(-1))[0] - 1
eta0 = m6[0]
nx = eta0.size
x = (np.arange(nx) - nx//2) * (2*np.pi/nx)
recenter = nx//2 - eta0.argmax()
fig, (growth, profile) = plt.subplots(1, 2, figsize=(8.5, 3.2), gridspec_kw={"width_ratios": (1, 1.18)})
fig.subplots_adjust(left=0.075, right=0.98, bottom=0.22, top=0.76, wspace=0.29)
fig.text(0.075, 0.91, "Tanaka case 21  /  Short waves grow away from the main crest", fontsize=13)
profile.plot(x, np.roll(eta0, recenter), color=INK_2, ls=":", lw=1.7, label="Initial wave", zorder=4)
for series, label, color in ((m6, "M6", "#206d50"), (nn, "Neural surrogate", BLUE)):
    finite = np.isfinite(series).all(-1)
    power = abs(np.fft.rfft(series[finite], axis=-1))**2
    share = power[:, 65:129].sum(-1) / power[:, 1:129].sum(-1)
    growth.plot(times[finite], share, color=color, label=label)
    if series is nn:
        growth.plot(times[last], share[-1], "o", color=color, ms=3)
    shift = optimal_displacement(series[last], eta0, 2*np.pi)
    aligned = np.roll(periodic_shift(series[last], -shift, 2*np.pi), recenter)
    profile.plot(x, aligned, color=color, label=label, lw=1)
    if series is nn:
        trough = np.argmin(aligned)
        profile.annotate("NN trough", (x[trough], aligned[trough]), xytext=(-5, 5), textcoords="offset points",
                         color=color, ha="right", fontsize=8)
growth.set(title="Upper half of the resolved band", xlabel="Time $t$", ylabel=r"Share of surface power, $65\leq k\leq128$",
           xlim=(0, 1000), yscale="log", yticks=[1e-12, 1e-9, 1e-6, 1e-3, 1])
growth.grid(axis="y", color=GRID, lw=0.5)
growth.legend(loc="lower right")
profile.set(title=f"Last finite NN frame, $t={times[last]:g}$", xlabel="Position relative to the aligned crest",
            ylabel=r"Elevation $\eta$", xlim=(-np.pi, np.pi))
profile.legend(loc="upper left", fontsize=7.5)
fig.text(0.075, 0.035, "The power share excludes the mean. Each final profile is shifted to best match the initial wave; "
         "M6 is shown as a trajectory, not exact truth.", fontsize=7.7, color=INK_2)
for ext in ("pdf", "png"):
    fig.savefig(OUT / f"tanaka-case21-short-waves.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)
plt.close(fig)
