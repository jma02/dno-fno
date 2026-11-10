"""Plot saved order and Fourier-cutoff checks of the Figure 12h M6 references."""

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dno-fno-mpl")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "outputs/stokes_reference_checks_20261110"
BLUE, ORANGE = "#2878b5", "#d9652c"

if __name__ == "__main__":
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
        "xtick.color": "#59616a", "ytick.color": "#59616a",
    })
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.98, top=0.77, bottom=0.085,
                        wspace=0.15, hspace=0.52)
    for row, regime, source, cases in (
        (0, "deep", "stokes_steepness_sweep_20261103", (28, 29, 19)),
        (1, "finite", "stokes_steepness_sweep_new_levels_20261107/finite", (9, 19, 29)),
    ):
        with np.load(ROOT / "outputs" / source / "stokes_trajs.npz") as reference:
            truth = reference["truth_eta"]
            times = reference["times"]
            modes, steepness = reference["carrier_modes"], reference["steepness"]
        checks = [(f"{regime}_M8_T200.npz", "eta_M8", "M8", BLUE)]
        if regime == "deep":
            checks.append(("deep_M6_band256_T200.npz", "eta_M6", "Cutoff 256", ORANGE))
        for filename, key, label, color in checks:
            with np.load(CHECKS / filename) as saved:
                np.testing.assert_array_equal(saved["times"], times)
                for column, case in enumerate(cases):
                    positions = np.flatnonzero(saved["cases"] == case)
                    if positions.size == 0:
                        continue
                    eta = saved[key][:, positions[0]]
                    finite = np.isfinite(eta).all(axis=-1)
                    error = 100 * np.linalg.norm(eta - truth[:, case], axis=-1) / np.linalg.norm(truth[:, case], axis=-1)
                    failure = np.flatnonzero(~finite)
                    stop = int(failure[0]) if failure.size else len(times)
                    visible = np.where(error[:stop] > 0, error[:stop], np.nan)
                    ax = axes[row, column]
                    ax.plot(times[:stop], visible, color=color, lw=1.8)
                    if failure.size:
                        time = times[stop]
                        ax.axvline(time, color=color, ls=":", lw=1.2)
                        ax.plot(time, 0.98, "x", color=color, ms=8, mew=2,
                                transform=ax.get_xaxis_transform())
                        height = 0.96 if label == "M8" else 0.81
                        ax.text(0.97, height, f"{label} nonfinite\nat t = {time:g}",
                                ha="right", va="top", transform=ax.transAxes, color=color)
                    else:
                        height = 0.94 if label == "M8" else 0.83
                        ax.text(0.97, height, f"{label}: max {np.max(error):.3g}%",
                                ha="right", va="top", transform=ax.transAxes, color=color)
                    print(f"{regime} k={modes[case]} ka={steepness[case]:.6g} {label}: "
                          f"max finite difference {np.max(error[:stop]):.9g}%, "
                          f"first nonfinite t={times[stop] if failure.size else 'none'}")
        for ax, case in zip(axes[row], cases, strict=True):
            ax.set(yscale="log", ylim=(1e-4, 300), xlim=(0, 205), xticks=(0, 50, 100, 150, 200))
            ax.set_title(f"k = {modes[case]},  ka = {steepness[case]:.4g}", loc="left", pad=12)
            ax.grid(axis="y", which="major", lw=0.7)
            ax.tick_params(axis="x", labelbottom=True)
            ax.minorticks_off()
    fig.suptitle("M6 reference checks", x=0.085, y=0.97, ha="left", fontsize=22)
    fig.text(0.085, 0.915, "Reference: M6, Fourier cutoff 128   ·   Δt = 0.01, T = 200", color="#59616a")
    fig.legend(handles=[
        Line2D([], [], color=BLUE, lw=2, label="M8 · cutoff 128"),
        Line2D([], [], color=ORANGE, lw=2, label="M6 · cutoff 256"),
        Line2D([], [], color="#59616a", marker="x", mew=2, ls="none", label="First nonfinite saved state"),
    ], loc="upper left", bbox_to_anchor=(0.078, 0.891), frameon=False, ncols=3)
    fig.text(0.085, 0.823, "Deep water · h = 10", fontsize=14)
    fig.text(0.085, 0.409, "Finite depth · kh = 1.5", fontsize=14)
    fig.supylabel(r"Surface difference from M6 (%)   $100\,\|\eta-\eta_{\mathrm{M6}}\|_2/\|\eta_{\mathrm{M6}}\|_2$", x=0.02, fontsize=12)
    fig.supxlabel("Time", y=0.025, fontsize=12)
    stem = ROOT / "paper-plots/figures/12i-stokes-reference-checks"
    for extension in ("png", "pdf"):
        fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)

    # Exact ka=0.30 and 0.25 at k=20; the original sweep did not contain 0.25.
    with np.load(ROOT / "outputs/stokes_steepness_sweep_20261103/stokes_trajs.npz") as reference:
        times = reference["times"]
        surfaces = reference["truth_eta"][:, 29:30]
    with np.load(CHECKS / "ka025/M6/stokes_trajs.npz") as saved:
        np.testing.assert_array_equal(saved["times"], times)
        np.testing.assert_array_equal(saved["steepness"], [0.25])
        surfaces = np.concatenate((surfaces, saved["truth_eta"]), axis=1)
    x = np.arange(surfaces.shape[-1]) * 2 * np.pi / surfaces.shape[-1]
    window = x <= 2 * (2 * np.pi / 20)
    frames = [int(np.argmin(abs(times - time))) for time in (0, 40, 100, 200)]
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, top=0.78, bottom=0.12, wspace=0.15, hspace=0.5)
    for row, ka in enumerate((0.30, 0.25)):
        for column, frame in enumerate(frames):
            ax = axes[row, column]
            if np.isfinite(surfaces[frame, row]).all():
                ax.plot(x[window], surfaces[frame, row, window], color=BLUE, lw=1.9)
            else:
                ax.text(0.5, 0.5, "M6 nonfinite", transform=ax.transAxes, ha="center", color=ORANGE)
            ax.set_title(f"ka = {ka:.2f}  ·  t = {times[frame]:g}", loc="left", pad=10)
            ax.set(xlim=(0, 2 * (2 * np.pi / 20)), xticks=(0, 0.2, 0.4, 0.6))
            ax.grid(axis="y", lw=0.7)
            ax.tick_params(axis="x", labelbottom=True)
    fig.suptitle("M6 surface profiles", x=0.075, y=0.97, ha="left", fontsize=22)
    fig.text(0.075, 0.905, "k = 20, h = 10 · Fourier cutoff 128 · Two wavelengths at fixed positions", color="#59616a")
    fig.supylabel(r"Surface elevation $\eta(x,t)$", x=0.02, fontsize=12)
    fig.supxlabel("Position x", y=0.025, fontsize=12)
    stem = ROOT / "paper-plots/figures/12j-stokes-reference-profiles"
    for extension in ("png", "pdf"):
        fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
    plt.close(fig)
