"""Mode weights of the data loss and the mode-balanced loss, as two figures (one per example).

Top row: one deep-water Benjamin--Feir simulation (JCP09 eq. 33 with the project carrier; carrier mode 10, sideband
offset 2, steepness 0.10 so beta = 1/sqrt(2), sideband ratio 0.07) for 100 linear carrier periods.
(a) eta at t = 0 and at the time the sidebands' L_L2 weight peaks; (b) the weight of the carrier and both sidebands
in L_L2 and in L_MB against time.

Bottom row: one shallow JONSWAP/TMA sea with half of the energy moving each way (peak mode 20, k_p h = 0.8,
gamma = 3.3, slope s = 0.04), relaxed by the Dommermuth adjustment (ramp 10 T_p, run 20 T_p) and then run for
16 T_p. (c) eta at the times when the L_L2 weight of the most energetic mode is largest and smallest within the last
4 T_p; (d) that mode's weight in L_L2 and in L_MB over those 4 T_p.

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


def mode_weights(eta: jax.Array, xi: jax.Array, k: jax.Array, depth: float) -> tuple[FloatArray, FloatArray,
                                                                                      FloatArray]:
    """Return each mode's weight in L_L2 and in L_MB, and its share of sum_j S_j, for modes 1..K."""
    q = project_fixed_band(dno_series_eval(eta, xi, k, depth, ORDER, pad_factor=PAD), k, maximum_wavenumber=BAND)
    band = slice(1, BAND + 1)
    q_power = np.abs(np.fft.rfft(np.asarray(q), axis=-1)[:, band]) ** 2
    eta_power = np.abs(np.fft.rfft(np.asarray(eta), axis=-1)[:, band]) ** 2
    wavenumbers = np.arange(1, BAND + 1, dtype=np.float64) * (2.0 * math.pi / LENGTH)
    scale = q_power + GRAVITY * wavenumbers * np.tanh(wavenumbers * depth) * eta_power
    activity = scale / (scale + 1.0e-4 * scale.max(-1, keepdims=True))
    return (q_power / q_power.sum(-1, keepdims=True), activity / activity.sum(-1, keepdims=True),
            scale / scale.sum(-1, keepdims=True))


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
    bf_eta, bf_xi, bf_t = simulate(State(eta=eta0, xi=xi0 - jnp.mean(xi0)),
                                   100 * 2.0 * math.pi / math.sqrt(GRAVITY * CARRIER), 0.4, bf_params)
    bf_l2, bf_mb, _ = mode_weights(bf_eta, bf_xi, k, bf_depth)
    sidebands = bf_l2[:, CARRIER - OFFSET - 1] + bf_l2[:, CARRIER + OFFSET - 1]
    bf_peak = int(sidebands.argmax())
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
    window = sea_t >= sea_t[-1] - 4.0 * peak_period
    sea_l2, sea_mb, sea_share = mode_weights(sea_eta[window], sea_xi[window], k, sea_depth)
    sea_mode = int(sea_share.mean(0).argmax()) + 1
    sea_window_t = sea_t[window]
    high, low = int(sea_l2[:, sea_mode - 1].argmax()), int(sea_l2[:, sea_mode - 1].argmin())
    print(f"sea mode k = {sea_mode}: share of S {100 * sea_share[:, sea_mode - 1].min():.1f}-"
          f"{100 * sea_share[:, sea_mode - 1].max():.1f}%, L2 weight {100 * sea_l2[low, sea_mode - 1]:.2f}% "
          f"(t = {sea_window_t[low]:.2f}) to {100 * sea_l2[high, sea_mode - 1]:.1f}% (t = {sea_window_t[high]:.2f}), "
          f"MB weight {100 * sea_mb[:, sea_mode - 1].min():.2f}-{100 * sea_mb[:, sea_mode - 1].max():.2f}%")

    # Match the paper: Times text with Computer Modern math, 9 pt at the printed 6.5 in width.
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "cm",
        "font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
        "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": "#8a8f94", "axes.labelcolor": "#0b0b0b", "text.color": "#0b0b0b",
        "xtick.color": "#52514e", "ytick.color": "#52514e", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3, "ytick.minor.size": 1.5, "ytick.minor.width": 0.4,
        "grid.color": "#e6e8ea", "grid.linewidth": 0.5, "lines.linewidth": 1.5, "legend.frameon": False,
        "legend.handlelength": 1.8, "legend.columnspacing": 1.2,
    })
    bf_fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(6.5, 2.3))
    sea_fig, (ax_c, ax_d) = plt.subplots(1, 2, figsize=(6.5, 2.3))
    for fig in (bf_fig, sea_fig):
        fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.17, wspace=0.3)
    x_plot = np.asarray(x)
    l2_color, mb_color, early, late = "#2a78d6", "#eb6834", "#9aa3ab", "#2a78d6"

    ax_a.plot(x_plot, np.asarray(bf_eta[0]), color=early, lw=1.0, label="$t = 0$")
    ax_a.plot(x_plot, np.asarray(bf_eta[bf_peak]), color=late, lw=1.0, label=f"$t = {bf_t[bf_peak]:.0f}$")
    ax_a.set(xlim=(0.0, LENGTH), ylim=(-0.024, 0.03), xlabel="$x$", ylabel="$\\eta$")
    ax_a.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)

    lower, upper = CARRIER - OFFSET - 1, CARRIER + OFFSET - 1
    ax_b.plot(bf_t, 0.5 * (bf_l2[:, lower] + bf_l2[:, upper]) / bf_l2[:, CARRIER - 1], color=l2_color, lw=1.6,
              label="$\\mathcal{L}_{L^2}$")
    ax_b.plot(bf_t, 0.5 * (bf_mb[:, lower] + bf_mb[:, upper]) / bf_mb[:, CARRIER - 1], color=mb_color, lw=1.6,
              label="$\\mathcal{L}_{\\mathrm{MB}}$")
    ax_b.set(yscale="log", xlim=(0.0, bf_t[-1]), ylim=(2.0e-3, 3.0), xlabel="$t$",
             ylabel="sideband weight / carrier weight")
    ax_b.grid(True, which="major")
    ax_b.legend(frameon=False, fontsize=8, loc="lower right")

    mode_hat = np.fft.rfft(np.asarray(sea_eta[window]), axis=-1)[:, sea_mode]
    component = 2.0 / NX * np.real(mode_hat[:, None] * np.exp(1j * sea_mode * x_plot[None, :]))
    ax_c.plot(x_plot, component[low], color=early, lw=1.2, label=f"$t = {sea_window_t[low]:.1f}$")
    ax_c.plot(x_plot, component[high], color=late, lw=1.2, label=f"$t = {sea_window_t[high]:.1f}$")
    ax_c.set(xlim=(0.0, LENGTH), xlabel="$x$", ylim=(-1.4 * np.abs(component).max(), 2.0 * np.abs(component).max()),
             ylabel=f"$\\eta_{{{sea_mode}}}$")
    ax_c.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)

    ax_d.plot(sea_window_t, 100 * sea_l2[:, sea_mode - 1], color=l2_color, lw=1.6,
              label="weight in $\\mathcal{L}_{L^2}$")
    ax_d.plot(sea_window_t, 100 * sea_share[:, sea_mode - 1], color=mb_color, lw=1.6,
              label="$S_k / \\Sigma_j S_j$")
    for index, color in ((low, early), (high, late)):
        ax_d.axvline(sea_window_t[index], color=color, lw=1.0, ls=":")
    ax_d.set(xlim=(sea_window_t[0], sea_window_t[-1]), ylim=(0.0, 14.0), yticks=(0, 5, 10), xlabel="$t$", ylabel="share of total (%)")
    ax_d.grid(True, which="major")
    ax_d.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)

    for ax, panel in zip((ax_a, ax_b, ax_c, ax_d), "abab", strict=True):
        ax.text(-0.14, 1.06, f"({panel})", transform=ax.transAxes, va="bottom", ha="left")
    OUT.mkdir(parents=True, exist_ok=True)
    for fig, suffix in ((bf_fig, "benjamin-feir"), (sea_fig, "two-way-sea")):
        stem = OUT / f"{args.output_name}-{suffix}"
        for extension in ("pdf", "png"):
            fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
        print(f"wrote {stem}.pdf")
