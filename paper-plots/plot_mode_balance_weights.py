"""Mode weights of the data loss and the mode-balanced loss, as two figures (one per example).

Figure 1: one deep-water Benjamin--Feir simulation (carrier mode 10, sideband offset 2, steepness 0.10,
sideband ratio 0.07) for 100 carrier periods. Plot the initial and late surfaces on common scales and trace
the mean weight per sideband as a percentage of the carrier weight between these snapshots.

Figure 2: one shallow two-way JONSWAP/TMA sea (peak mode 20, k_p h = 0.8, gamma = 3.3, slope s = 0.04),
relaxed by the Dommermuth adjustment (ramp 10 T_p, run 20 T_p) and then run for 16 T_p. For the mode with
the largest mean S_k over the final 2.5 T_p, show the two contributions to S_k and the modal averaging
weight in each loss.

All runs use the paper's settings: N = 1024 on [0, 2 pi), band K = 128, Craig--Sulem order M = 6 with 2x padding,
GL2 with dt = 0.01 and four fixed-point iterations. Labels q = G(eta) xi are recomputed at M = 6 and projected onto
|k| <= K. Weights: L_L2 gives mode k the share |q_k|^2 / sum_j |q_j|^2; L_MB gives w_k / sum_j w_j with
w_k = S_k / (S_k + 1e-4 S_max) and S_k = |q_k|^2 + omega_k^2 |eta_k|^2.

Run with `uv run python paper-plots/plot_mode_balance_weights.py [--gpu]`.
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dno-fno-mpl")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from solver.gen_data.benjamin_feir_jcp09 import build_initial_conditions, deep_water_proxy_depth  # noqa: E402
from solver.gen_data.jonswap_tma import (  # noqa: E402
    JonswapTmaParameters,
    ResolvedBand,
    build_jonswap_tma_initial_condition,
    jonswap_tma_spectrum,
)
from solver.gen_data.pipeline.dno_target import project_fixed_band  # noqa: E402
from solver.solvers.dno_series_jax import build_grid, dno_series_eval  # noqa: E402
from solver.solvers.time_integrator import SolverParams, State, make_solver_params, rollout  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper-plots/figures"
NX, LENGTH, GRAVITY, BAND, ORDER, PAD, DT = 1024, 2.0 * math.pi, 1.0, 128, 6, 2, 0.01
CARRIER, OFFSET, STEEPNESS, RATIO = 10, 2, 0.10, 0.07
SEA_PEAK, SEA_PEAK_DEPTH, SEA_GAMMA, SEA_SLOPE, SEA_RIGHT, SEA_SEED = 20, 0.8, 3.3, 0.04, 0.5, 2026120201
BF_MODES = ((CARRIER, "carrier", "#2a78d6"), (CARRIER - OFFSET, "lower sideband", "#eb6834"),
            (CARRIER + OFFSET, "upper sideband", "#1f9e6f"))
FloatArray = NDArray[np.float64]


def simulate(state: State, final_time: float, saved_dt: float, params: SolverParams) -> tuple[jax.Array, jax.Array,
                                                                                           FloatArray]:
    """Integrate with GL2 and return the saved eta, xi and times."""
    times = saved_dt * jnp.arange(int(final_time / saved_dt + 1.0e-9) + 1, dtype=jnp.float64)
    trajectory = jax.jit(lambda initial: rollout(
        initial, times, params, save_gxi=False, substeps_per_interval=round(saved_dt / DT), method="gl2_if",
        implicit_iterations=4, zero_mean_xi=True,
    ))(state)
    if not (np.isfinite(trajectory["eta"]).all() and np.isfinite(trajectory["xi"]).all()):
        raise FloatingPointError("simulation produced non-finite states")
    return trajectory["eta"], trajectory["xi"], np.asarray(times)


def mode_weights(
    eta: jax.Array, xi: jax.Array, k: jax.Array, depth: float,
) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return modal averaging weights for each loss, Neumann power, and the reference scale for modes 1..K."""
    q = project_fixed_band(dno_series_eval(eta, xi, k, depth, ORDER, pad_factor=PAD), k, maximum_wavenumber=BAND)
    band = slice(1, BAND + 1)
    q_power = np.abs(np.fft.rfft(np.asarray(q), axis=-1)[:, band]) ** 2
    eta_power = np.abs(np.fft.rfft(np.asarray(eta), axis=-1)[:, band]) ** 2
    wavenumbers = np.arange(1, BAND + 1, dtype=np.float64) * (2.0 * math.pi / LENGTH)
    scale = q_power + GRAVITY * wavenumbers * np.tanh(wavenumbers * depth) * eta_power
    activity = scale / (scale + 1.0e-4 * scale.max(-1, keepdims=True))
    return (q_power / q_power.sum(-1, keepdims=True), activity / activity.sum(-1, keepdims=True),
            q_power, scale)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Use GPU instead of CPU.")
    parser.add_argument("--output-name", default="mode-balance-weights")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cuda" if args.gpu else "cpu")
    x, k = build_grid(NX, LENGTH)
    filter_fraction = BAND / (NX // 2)  # the band as a fraction of the Nyquist wavenumber NX / 2

    # Benjamin--Feir.
    bf_depth = deep_water_proxy_depth(LENGTH)
    eta0, xi0 = build_initial_conditions(
        x=x, carrier_modes=np.array([CARRIER]), sideband_offsets=np.array([OFFSET]),
        carrier_steepnesses=np.array([STEEPNESS]), perturbation_ratios=np.array([RATIO]),
        translations=np.array([0.0]), length=LENGTH, gravity=GRAVITY,
    )
    eta0 = project_fixed_band(eta0[0], k, maximum_wavenumber=BAND)
    xi0 = project_fixed_band(xi0[0], k, maximum_wavenumber=BAND)
    bf_params = make_solver_params(NX, LENGTH, bf_depth, gravity=GRAVITY, dno_order=ORDER, pad_factor=PAD,
                                   filter_fraction=filter_fraction)
    carrier_period = 2.0 * math.pi / math.sqrt(GRAVITY * CARRIER)
    bf_eta, bf_xi, bf_t = simulate(State(eta=eta0, xi=xi0 - jnp.mean(xi0)),
                                   100 * carrier_period, 0.4, bf_params)
    bf_l2, bf_mb, _, _ = mode_weights(bf_eta, bf_xi, k, bf_depth)
    sideband_cols = [CARRIER - OFFSET - 1, CARRIER + OFFSET - 1]
    sideband_l2 = bf_l2[:, sideband_cols].mean(axis=1)
    bf_peak = int(sideband_l2.argmax())
    interval = slice(0, bf_peak + 1)
    bf_periods = bf_t[interval] / carrier_period
    l2_percent = 100 * sideband_l2[interval] / bf_l2[interval, CARRIER - 1]
    mb_percent = 100 * bf_mb[interval, sideband_cols].mean(axis=1) / bf_mb[interval, CARRIER - 1]
    print(f"BF mean sideband weight as % of carrier: relative L2 {l2_percent[0]:.2f} to "
          f"{l2_percent[-1]:.1f}; mode-balanced range {mb_percent.min():.1f} to {mb_percent.max():.1f}")
    for mode, label, _ in BF_MODES:
        print(f"BF {label} (k = {mode}): L2 weight {100 * bf_l2[0, mode - 1]:.2f}% at t = 0, "
              f"{100 * bf_l2[bf_peak, mode - 1]:.1f}% at t = {bf_t[bf_peak]:.1f}; "
              f"MB weight {100 * bf_mb[0, mode - 1]:.2f}% at t = 0, {100 * bf_mb[bf_peak, mode - 1]:.2f}% at peak")

    # Shallow two-way JONSWAP/TMA sea.
    sea_depth = SEA_PEAK_DEPTH / SEA_PEAK
    band = ResolvedBand(LENGTH, float(BAND))
    probe = JonswapTmaParameters(sea_depth, 1.0, float(SEA_PEAK), SEA_GAMMA, SEA_RIGHT)
    spectrum = jonswap_tma_spectrum(probe, band=band, gravity=GRAVITY)
    height = 4.0 * SEA_SLOPE / math.sqrt(float(np.sum(spectrum.wavenumbers**2 * spectrum.energy_fractions))
                                         * max(SEA_RIGHT, 1.0 - SEA_RIGHT))
    peak_frequency = math.sqrt(GRAVITY * SEA_PEAK * math.tanh(SEA_PEAK * sea_depth))
    peak_period = 2.0 * math.pi / peak_frequency
    print(f"sea: depth {sea_depth:.4f}, H_s {height:.5f}, H_s/(2h) {height / (2 * sea_depth):.3f} (paper cap 0.16), "
          f"omega(K)/omega_p {math.sqrt(GRAVITY * BAND * math.tanh(BAND * sea_depth)) / peak_frequency:.2f} "
          f"(paper minimum 2.5), T_p {peak_period:.3f}")
    rng = np.random.default_rng(SEA_SEED)
    linear = build_jonswap_tma_initial_condition(
        np.asarray(x), parameters=probe._replace(significant_height=height),
        phase_right=rng.uniform(0.0, 2.0 * math.pi, spectrum.wavenumbers.size),
        phase_left=rng.uniform(0.0, 2.0 * math.pi, spectrum.wavenumbers.size), band=band, gravity=GRAVITY,
    )
    sea_eta0 = project_fixed_band(jnp.asarray(linear.eta), k, maximum_wavenumber=BAND)
    sea_xi0 = project_fixed_band(jnp.asarray(linear.xi), k, maximum_wavenumber=BAND)
    ramp_params = make_solver_params(NX, LENGTH, sea_depth, gravity=GRAVITY, dno_order=ORDER, pad_factor=PAD,
                                     filter_fraction=filter_fraction, nonlinear_ramp_time=10.0 * peak_period,
                                     nonlinear_ramp_order=4)
    adjusted_eta, adjusted_xi, _ = simulate(State(eta=sea_eta0, xi=sea_xi0 - jnp.mean(sea_xi0)), 20.0 * peak_period,
                                            0.08, ramp_params)
    sea_params = make_solver_params(NX, LENGTH, sea_depth, gravity=GRAVITY, dno_order=ORDER, pad_factor=PAD,
                                    filter_fraction=filter_fraction)
    sea_eta, sea_xi, sea_t = simulate(State(eta=adjusted_eta[-1], xi=adjusted_xi[-1]), 16.0 * peak_period, 0.04,
                                      sea_params)
    start = sea_t[-1] - 2.5 * peak_period
    window = sea_t >= start
    elapsed_periods = (sea_t[window] - start) / peak_period
    sea_l2, sea_mb, q_power, scale = mode_weights(sea_eta[window], sea_xi[window], k, sea_depth)
    index = int(scale.mean(axis=0).argmax())
    mode = index + 1
    mode_scale = scale[:, index]
    neumann_part = q_power[:, index] / mode_scale.mean()
    total_scale = mode_scale / mode_scale.mean()
    l2_weight, mb_weight = sea_l2[:, index], sea_mb[:, index]
    print(f"sea mode {mode}, t = {sea_t[window][0]:.2f} to {sea_t[-1]:.2f}: "
          f"S / mean S = {total_scale.min():.3f} to {total_scale.max():.3f}; "
          f"L2 weight {100 * l2_weight.min():.3f} to {100 * l2_weight.max():.2f}%, "
          f"MB weight {100 * mb_weight.min():.3f} to {100 * mb_weight.max():.3f}%")

    # Match the paper's other figures: STIX (a Times face) for text and math, 9 pt at the printed 6.5 in width.
    plt.rcParams.update({
        "font.family": "STIXGeneral", "mathtext.fontset": "stix",
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": "#8a8f94", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
        "xtick.color": "#52514e", "ytick.color": "#52514e", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "ytick.minor.size": 1.5, "ytick.minor.width": 0.4,
        "grid.color": "#e6e8ea", "grid.linewidth": 0.5, "lines.linewidth": 1.5, "legend.frameon": False,
        "legend.handlelength": 1.8, "legend.columnspacing": 1.2,
    })
    ink, blue, orange = "#293846", "#28679a", "#b85320"
    bf_fig = plt.figure(figsize=(6.5, 3.05))
    rows = bf_fig.add_gridspec(2, 1, left=0.12, right=0.97, top=0.91, bottom=0.15,
                               hspace=0.63, height_ratios=(0.88, 1.12))
    snapshots = rows[0].subgridspec(1, 2, wspace=0.18)
    initial = bf_fig.add_subplot(snapshots[0])
    late = bf_fig.add_subplot(snapshots[1], sharex=initial, sharey=initial)
    for ax, index in ((initial, 0), (late, bf_peak)):
        surface = np.asarray(bf_eta[index])
        ax.fill_between(x, surface, color="#dce9f1")
        ax.plot(x, surface, color=blue, lw=1.05)
        ax.set(xlabel="$x$", xlim=(0, LENGTH), ylim=(-0.024, 0.024), yticks=(-0.02, 0, 0.02),
               xticks=(0, math.pi, LENGTH), xticklabels=("$0$", r"$\pi$", r"$2\pi$"))
        snapshot_time = bf_t[index] / carrier_period
        ax.set_title(f"$t/T_c = {snapshot_time:.1f}$", loc="left", fontsize=9, pad=3)
    initial.set_ylabel(r"Elevation $\eta$")
    late.tick_params(labelleft=False)
    initial.text(-0.26, 1.0, "(a)", transform=initial.transAxes, va="top")

    weight_row = rows[1].subgridspec(1, 2, width_ratios=(0.61, 0.24), wspace=0)
    ax_b = bf_fig.add_subplot(weight_row[0])
    ax_b.plot(bf_periods, l2_percent, color=blue, label=r"Relative $L^2$")
    ax_b.plot(bf_periods, mb_percent, color=orange, ls="--", label="Mode-balanced")
    ax_b.scatter(bf_periods[[0, -1]], l2_percent[[0, -1]], s=11, color=blue, zorder=3, clip_on=False)
    for i, offset, align, digits in ((0, (5, -2), "left", 2), (-1, (-5, -9), "right", 0)):
        ax_b.annotate(f"{l2_percent[i]:.{digits}f}%", (bf_periods[i], l2_percent[i]), xytext=offset,
                      textcoords="offset points", color=blue, fontsize=8, ha=align, va="top")
    ax_b.set(xlabel=r"Elapsed time (carrier periods $T_c$)", ylabel="Weight (% of carrier)",
             xlim=(0, 100), xticks=(0, 25, 50, 75, 100), yscale="log", ylim=(0.095, 165),
             yticks=(0.1, 1, 10, 100), yticklabels=("0.1%", "1%", "10%", "100%"))
    ax_b.minorticks_off()
    ax_b.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax_b.text(-0.17, 1.0, "(b)", transform=ax_b.transAxes, va="top")

    sea_fig, (ax_c, ax_d) = plt.subplots(2, 1, sharex=True, figsize=(6.5, 2.95))
    sea_fig.subplots_adjust(left=0.12, right=0.73, top=0.96, bottom=0.16, hspace=0.34)

    ax_c.fill_between(elapsed_periods, 0, neumann_part, facecolor="#a9cce4", label=r"Neumann data $|\hat q_k|^2$")
    ax_c.fill_between(elapsed_periods, neumann_part, total_scale, facecolor="#e2e5e7",
                      label=r"Elevation $\omega_k^2 |\hat\eta_k|^2$")
    ax_c.plot(elapsed_periods, neumann_part, color=blue, lw=0.9)
    ax_c.plot(elapsed_periods, total_scale, color=ink, lw=1.25, label=r"Sum $S_k$")
    ax_c.set(ylabel="Scale / mean $S_k$", ylim=(0, 1.15), yticks=(0, 0.5, 1))
    handles, labels = ax_c.get_legend_handles_labels()
    ax_c.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax_c.tick_params(axis="x", bottom=False)

    ax_d.plot(elapsed_periods, l2_weight / l2_weight.mean(), color=blue,
              label=r"Relative $L^2$")
    ax_d.plot(elapsed_periods, mb_weight / mb_weight.mean(), color=orange, ls="--",
              label="Mode-balanced")
    ax_d.set(ylabel="Weight / mean weight", yticks=(0, 1, 2), ylim=(0, 2.5),
             xlabel=r"Elapsed time (peak periods $T_p$)", xlim=(0, 2.5), xticks=np.arange(0, 2.51, 0.5))
    ax_d.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    for ax, panel in ((ax_c, "(a)"), (ax_d, "(b)")):
        ax.text(-0.17, 1.0, panel, transform=ax.transAxes, va="top", ha="left")

    OUT.mkdir(parents=True, exist_ok=True)
    for fig, suffix in ((bf_fig, "benjamin-feir"), (sea_fig, "two-way-sea")):
        stem = OUT / f"{args.output_name}-{suffix}"
        for extension in ("pdf", "png"):
            fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
        print(f"wrote {stem}.pdf")
