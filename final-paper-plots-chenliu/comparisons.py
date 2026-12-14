"""Render the original timing panels and cached trajectories, without running the GPU benchmarks."""

import json

import numpy as np
from matplotlib import patheffects
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MultipleLocator, NullLocator

from scripts.held_out_figures import focused_panels, runtime_samples
from style import (
    BLUE, DATA, FAMILIES, GRAY, GREEN, INK, LIGHT, PANEL, RED, SKY, WIDTH,
    panel_title, plt, save, scientific,
)

HALO = [patheffects.withStroke(linewidth=5.6, foreground="white")]
CS = ("#949494", "#797979", "#606060", "#434343", "#272727")
CS_GREENS = ("#749a86", "#598872", "#38745a", "#245f48", "#124633")
DRIFT_REFERENCE = "#898781"


def log_axis(ax: Axes) -> None:
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    ax.yaxis.set_minor_locator(NullLocator())


def runtime_panel(ax: Axes, letter: str, title: str, seconds: dict[str, float], samples: np.ndarray) -> None:
    """Use M6 only for its runtime. The padded M6 solver supplies the reference trajectories."""
    orders = range(1, 6)
    errors = np.nanmedian(samples[:5], axis=1)
    model_error = np.nanmedian(samples[-1])
    wall = [seconds[f"M{m}"] for m in orders]
    panel_title(ax, letter, title)
    log_axis(ax)
    ax.set(ylim=(min(*errors, model_error) / 4, max(errors) * 7))
    ax.axvline(seconds["M6"], color="#767676", ls=":", lw=2.3)
    ax.plot(wall, errors, "-o", lw=2.6, color=GRAY, ms=7.5, mfc="white", mew=2.2)
    for m, t, e in zip(orders, wall, errors, strict=True):
        n = np.isfinite(samples[m - 1]).sum()
        label = f"$M={m}$" + ("" if n == samples.shape[1] else f" ({n}/{samples.shape[1]})")
        ax.annotate(label, (t, e), xytext=(-10, -3) if m == 2 else (8, 6), textcoords="offset points",
                    ha="right" if m == 2 else "left", color=GRAY, fontsize=14)
    ax.plot(seconds["model"], model_error, "*", color=BLUE, ms=18, mec="white", mew=0.8, zorder=4)
    ax.annotate(f"${scientific(model_error)}$", (seconds["model"], model_error),
                xytext=(0, -12), textcoords="offset points", ha="center", va="top", color=BLUE)


def runtime_legend(fig: Figure, m6_label: str) -> None:
    fig.legend(handles=[
        Line2D([], [], color=GRAY, marker="o", mfc="white", mew=2, ms=9, label="Craig–Sulem series"),
        Line2D([], [], color=BLUE, marker="*", ls="", ms=19, label=r"Learned surrogate $G_\theta$"),
        Line2D([], [], color="#767676", ls=":", label=m6_label),
    ], loc="upper center", ncol=3, bbox_to_anchor=(0.53, 0.993))


def runtime() -> None:
    for device, timings, learned, limits, suffix in (
        ("RTX 6000 Ada", DATA / "ada_e10_timing_T200_exact_w128",
         DATA / "ada_e10_test_panel_T200_exact_w128", (0.8, 3.8), ""),
        ("H100", DATA / "modal_h100_timing_T200_exact_w128_e10",
         DATA / "modal_h100_e10_test_panel_T200_exact_w128", (0.9, 2.8), "-h100"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 8.5), sharex=True)
        fig.subplots_adjust(left=0.103, right=0.985, top=0.86, bottom=0.112, hspace=0.32, wspace=0.21)
        for ax, letter, (family, title) in zip(axes.flat, "abcd", FAMILIES, strict=True):
            path, = timings.glob(f"*_{family}.json")
            timing = json.loads(path.read_text())
            seconds, samples = runtime_samples(timing, family, PANEL / "classical", learned, "terminal")
            runtime_panel(ax, letter, title, seconds, samples)
            ax.set_xlim(limits)
            ax.set_xticks(np.arange(1, limits[1], 0.5))
        runtime_legend(fig, r"Reference runtime ($M=6$)")
        fig.supxlabel(f"Wall-clock seconds per rollout on {device}", y=0.018, fontsize=17)
        fig.supylabel(r"Median relative error in $\eta$ at $T=200$", x=0.012, y=0.49, fontsize=17)
        save(fig, "accuracy-vs-runtime" + suffix)


def focused_runtime() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 9.6))
    fig.subplots_adjust(left=0.103, right=0.985, top=0.865, bottom=0.205, hspace=0.42, wspace=0.21)
    for ax, letter, (title, seconds, samples, limits) in zip(axes.flat, "abcd", focused_panels(), strict=True):
        runtime_panel(ax, letter, title, seconds, samples)
        ax.set_xlim(limits)
        ax.xaxis.set_major_locator(MultipleLocator(0.2))
        n = np.isfinite(samples[5]).sum()
        if n < samples.shape[1]:
            ax.annotate(f"Unpadded M6 failed in {samples.shape[1] - n}/{samples.shape[1]} cases", (seconds["M6"], 1),
                        xycoords=("data", "axes fraction"), xytext=(-8, -6), textcoords="offset points",
                        ha="right", va="top", color=GRAY, fontsize=13)
    for row in axes:
        low, high = zip(*(ax.get_ylim() for ax in row), strict=True)
        for ax in row:
            ax.set_ylim(min(low) / 1.7, max(high))
    runtime_legend(fig, r"Unpadded $M=6$ runtime")
    fig.supxlabel("Wall-clock seconds per rollout on RTX 6000 Ada", y=0.119, fontsize=17)
    fig.supylabel(r"Median relative error in $\eta$ against padded M6", x=0.012, y=0.535, fontsize=17)
    fig.text(0.103, 0.068, r"The padded M6 reference stays valid through $T=53.6$ for all 32 focused wave groups (16 per depth).",
             fontsize=14, color=GRAY)
    fig.text(0.103, 0.032, r"Crest errors use each group's highest valid M6 crest. Timings use the median crest time "
             r"($76.8$ at finite depth, $80$ in deep water).", fontsize=14, color=GRAY)
    save(fig, "accuracy-vs-runtime-focused")


def histories() -> None:
    data = dict(np.load(PANEL / "error_vs_time.npz"))
    times = data["times"][1:]  # The common initial state has exactly zero error and drift.
    model = "s004_c45_had0_normuon_fb_d384_e10_f32"
    for name, suffix, ylabel in (
        ("error-vs-time", "", r"Mean relative error in $\eta$"),
        ("hamiltonian-drift", "_energy", r"Mean relative drift $|H(t)-H(0)|\,/\,H(0)$"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 8.5), sharex=True)
        fig.subplots_adjust(left=0.101, right=0.931, top=0.86, bottom=0.112, hspace=0.32, wspace=0.365)
        for ax, letter, (family, title) in zip(axes.flat, "abcd", FAMILIES, strict=True):
            panel_title(ax, letter, title)
            log_axis(ax)
            labels = []
            methods = [(str(m), color) for m, color in enumerate(CS_GREENS, 1)]
            if suffix:
                methods.append(("reference", DRIFT_REFERENCE))
            methods.append((model, BLUE))
            for method, color in methods:
                values = np.abs(data[f"{family}_{method}{suffix}"][1:]).mean(axis=1)
                label = r"$G_\theta$" if method == model else "M6" if method == "reference" else f"M{method}"
                ax.plot(times, values, color=color, lw=3.2 if method == model else 1.85,
                        ls="--" if method == "reference" else "-", solid_capstyle="butt",
                        path_effects=HALO if method == model else [])
                labels.append((float(np.log10(values[-1])), label, color))
            ax.set(xlim=(0, times[-1]), xticks=(0, 50, 100, 150, 200))
            ax.margins(y=0.09)
            # Give each end label at least one line of space, even where the curves meet.
            low, high = np.log10(ax.get_ylim())
            gap = (high - low) * 0.11
            ends = sorted(labels)
            levels = []
            for i, (y, _, _) in enumerate(ends):
                levels.append(max(y, levels[-1] + gap if i else low + 0.4 * gap))
            for i in reversed(range(len(levels))):
                levels[i] = min(levels[i], levels[i + 1] - gap if i + 1 < len(levels) else high - 0.4 * gap)
            for (end, label, color), y in zip(ends, levels, strict=True):
                ax.annotate(label, (times[-1], 10 ** end), xytext=(1.055, 10 ** y),
                            textcoords=("axes fraction", "data"), va="center", fontsize=13,
                            color=GRAY if color in CS_GREENS else color, annotation_clip=False,
                            arrowprops=dict(arrowstyle="-", color=color, lw=1.1, shrinkA=2, shrinkB=1))
        series = tuple(Line2D([], [], color=c) for c in CS_GREENS)
        handles = [series, Line2D([], [], color=BLUE, lw=3.2)]
        legend = ["Craig–Sulem series (M1–M5)", r"Learned surrogate $G_\theta$"]
        if suffix:
            handles.append(Line2D([], [], color=DRIFT_REFERENCE, ls="--"))
            legend.append("Reference (M6)")
        fig.legend(handles=handles, labels=legend, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)},
                   loc="upper center", ncol=len(handles), bbox_to_anchor=(0.51, 0.993))
        fig.supxlabel("Time $t$", y=0.018, fontsize=17)
        fig.supylabel(ylabel, x=0.012, y=0.49, fontsize=17)
        save(fig, name)


def mode_shares() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 4.7))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.765, bottom=0.2, wspace=0.31)
    examples = (("benjamin_feir", 30, "Benjamin–Feir", 45), ("jonswap_tma", 24, "Shallow JONSWAP/TMA", 100))
    modes = np.arange(1, 129)
    for ax, letter, (family, case, title, last) in zip(axes, "ab", examples, strict=True):
        with np.load(DATA / "test_panel_x2_32_T200" / f"{family}_trajs.npz") as archive:
            q = np.fft.rfft(archive["truth_gxi"][[0, -1], case])[:, 1:129]
            eta = np.fft.rfft(archive["truth_eta"][[0, -1], case])[:, 1:129]
            h = min(5, archive["depths"][case])
        weights = abs(q)**2 + modes * np.tanh(h * modes) * abs(eta)**2
        # Normalize over all 128 modes before selecting the visible part of the spectrum.
        first, last_frame = (weights / weights.sum(axis=1, keepdims=True))[:, :last]
        change = last_frame - first
        ax.axhline(0, color=LIGHT, lw=1.4, zorder=0)
        ax.bar(modes[:last], change, width=0.84, color=np.where(change > 0, SKY, RED))
        grown = np.flatnonzero((first < 0.01) & (last_frame >= 0.05))
        if grown.size:
            ax.text(0.98, 0.95, "\n".join(rf"$k={i+1}$   {first[i]:.2g} → {last_frame[i]:.2g}" for i in grown),
                    ha="right", va="top", transform=ax.transAxes, fontsize=14, linespacing=1.5)
        panel_title(ax, letter, title)
        ax.set(xlim=(0, last + 1), xlabel="Fourier mode $k$")
        ax.margins(y=0.10)
    fig.legend(handles=[Patch(facecolor=SKY, label="Increased share"), Patch(facecolor=RED, label="Decreased share")],
               ncol=2, loc="upper center", bbox_to_anchor=(0.53, 1.01), handlelength=1.2)
    axes[0].set_ylabel(r"Change in share of $S_k$, $t=0$ to $200$")
    save(fig, "../temp-paper-plots/chenliu/mode_share_growth")


def steepness() -> None:
    # The solver import sets a global math font for its rollout movies.
    with plt.rc_context():
        from solver.gen_data.jonswap_tma import JonswapTmaParameters, ResolvedBand, jonswap_tma_spectrum
        from solver.gen_data.jonswap_tma_sampling import SLOPE_BOUNDS
        from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS

    # The two follow-up sweeps use the same seas at different heights.
    numerics = PAPER_ROLLOUT_NUMERICS["jonswap_tma"]
    band = ResolvedBand(numerics.length, numerics.target_maximum_wavenumber)
    slopes, levels, fractions, seas = [], [], [], []
    errors: dict[str, list[np.ndarray]] = {key: [] for key in ("2", "3", "4", "hero")}
    for suffix, draw in (("", 0), ("_b", 1), ("_c", 1)):
        sweep = DATA / f"jonswap_steepness_sweep_20261112{suffix}"
        with np.load(sweep / "jonswap_tma_trajs.npz") as saved:
            levels.append(saved["steepness"])
            fractions.append(saved["right_moving_fraction"])
            seas.append(100 * draw + saved["base_case"])
            for h, hs, kp, gamma, r in zip(saved["depths"], saved["significant_height"], saved["peak_wavenumber"],
                                           saved["peak_enhancement"], saved["right_moving_fraction"], strict=True):
                spectrum = jonswap_tma_spectrum(JonswapTmaParameters(
                    depth=float(h), significant_height=1.0, peak_wavenumber=float(kp), peak_enhancement=float(gamma),
                    right_moving_fraction=float(r)), band=band)
                slopes.append(hs / 4 * np.sqrt(np.sum(spectrum.energy_fractions * spectrum.wavenumbers**2) * max(r, 1-r)))
        record = {**json.loads((sweep / "classical/jonswap_tma.json").read_text())["orders"],
                  **json.loads((sweep / "s004_c45_f32/jonswap_tma.json").read_text())["orders"]}
        for key, rows in errors.items():
            rows.append(np.array([np.inf if v is None else v for v in record[key]["terminal_eta_errors"]]))
    level, direction, sea = map(np.concatenate, (levels, fractions, seas))
    slope = np.array(slopes)
    samples = {name: np.concatenate(values) for name, values in errors.items()}
    ratio = samples["hero"] / samples["3"]

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 8.7), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.105, right=0.968, top=0.865, bottom=0.112, hspace=0.29, wspace=0.105)
    groups = (("One direction", "$r=0$ or $1$", direction != 0.5), ("Two directions", "$r=1/2$", direction == 0.5))
    for (top, bottom), (title, split, members), letters in zip(axes.T, groups, ("ac", "bd"), strict=True):
        masks = [members & (level == s) for s in np.unique(level)]
        masks = [k for k in masks if k.sum() >= 3]
        x = [np.median(slope[k]) for k in masks]
        panel_title(top, letters[0], f"{title}  ({split})")
        panel_title(bottom, letters[1], title)
        for ax in (top, bottom):
            log_axis(ax)
            ax.axvspan(*SLOPE_BOUNDS, color=GREEN, lw=0, zorder=0)
        for m, color in zip(("2", "3", "4"), CS[::2], strict=True):
            y = [np.median(samples[m][k]) for k in masks]
            top.plot(x, y, "-o", color=color, lw=2.2, ms=6.5, mfc="white", mew=1.8)
            top.annotate(f"M{m}", (x[0], y[0]), xytext=(-10, {"2": 7, "3": -6, "4": 0}[m]),
                         textcoords="offset points", ha="right", va="center", fontsize=14)
        top.plot(x, [np.median(samples["hero"][k]) for k in masks], "-*", color=BLUE, ms=13,
                 lw=2.8, mec="white", mew=0.65, zorder=5)
        for one in np.unique(sea[members]):
            indices = np.flatnonzero(members & (sea == one))
            indices = indices[np.argsort(slope[indices])]
            bottom.plot(slope[indices], ratio[indices], "-o", ms=3.8, lw=1.35, color=SKY, alpha=0.34)
        bottom.axhline(1, color=RED, ls="--", lw=1.65)
        bottom.plot(x, [np.median(ratio[k]) for k in masks], color=INK, lw=3.1)
    axes[0, 0].set(xlim=(0.015, 0.09), xticks=np.arange(2, 10) / 100, ylabel=r"Median relative error in $\eta$ at $T=200$")
    axes[1, 0].set_ylabel("Surrogate error / M3 error")
    fig.supxlabel("Per-direction RMS slope $s$", y=0.017, fontsize=17)
    fig.legend(handles=[
        Line2D([], [], color=GRAY, marker="o", mfc="white", mew=2, label="Craig–Sulem"),
        Line2D([], [], color=BLUE, marker="*", ms=13, label="Surrogate"),
        Line2D([], [], color=SKY, alpha=0.5, lw=1.5, marker="o", ms=4, label="Individual sea"),
        Line2D([], [], color=INK, lw=3, label="Median ratio"),
        Patch(facecolor=GREEN, label="Training range"),
    ], ncol=5, loc="upper center", bbox_to_anchor=(0.53, 0.993), handlelength=1.6, columnspacing=1.25)
    save(fig, "jonswap-steepness")
