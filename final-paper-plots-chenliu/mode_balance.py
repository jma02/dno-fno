"""Mode weights of the data loss and the mode-balanced loss (manuscript Figures 6 and 7).

Figure 6 follows one deep-water Benjamin--Feir simulation (carrier mode 10, sideband offset 2, steepness 0.10,
sideband ratio 0.07) for 100 carrier periods. It shows the initial and late surfaces on common scales and traces
the mean weight per sideband as a percentage of the carrier weight between these snapshots.

Figure 7 follows one shallow two-way JONSWAP/TMA sea (peak mode 20, k_p h = 0.8, gamma = 3.3, slope s = 0.04),
relaxed by the Dommermuth adjustment (ramp 10 T_p, run 20 T_p) and then run for 16 T_p. For the mode with
the largest mean S_k over the final 2.5 T_p, it shows the two contributions to S_k and the modal averaging
weight in each loss.

Both runs use the paper's settings: N = 1024 on [0, 2 pi), band K = 128, Craig--Sulem order M = 6 with 2x padding,
GL2 with dt = 0.01 and four fixed-point iterations. Labels q = G(eta) xi are recomputed at M = 6 and projected onto
|k| <= K. Weights: L_L2 gives mode k the share |q_k|^2 / sum_j |q_j|^2; L_MB gives w_k / sum_j w_j with
w_k = S_k / (S_k + 1e-4 S_max) and S_k = |q_k|^2 + omega_k^2 |eta_k|^2.

These two figures keep the layout they were drawn with for the manuscript: 6.5 in wide, with print-size fonts
and bold panel letters, rather than the 12.8 in canvas of the other figures.
"""

import math

import numpy as np

from style import BLUE, INK, LIGHT, RED, SKY, plt, save

NX, LENGTH, GRAVITY, BAND, ORDER, PAD, DT = 1024, 2.0 * math.pi, 1.0, 128, 6, 2, 0.01
CARRIER, OFFSET, STEEPNESS, RATIO = 10, 2, 0.10, 0.07
SEA_PEAK, SEA_PEAK_DEPTH, SEA_GAMMA, SEA_SLOPE, SEA_RIGHT, SEA_SEED = 20, 0.8, 3.3, 0.04, 0.5, 2026120201
BF_MODES = ((CARRIER, "carrier"), (CARRIER - OFFSET, "lower sideband"), (CARRIER + OFFSET, "upper sideband"))

# figures4papers settings at print size. Math uses the text font, so no text is serif.
RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic", "mathtext.bf": "sans:bold",
    "mathtext.sf": "sans", "mathtext.fallback": "stixsans",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.9, "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
    "xtick.color": "black", "ytick.color": "black", "xtick.major.width": 0.9, "ytick.major.width": 0.9,
    "xtick.major.size": 3, "ytick.major.size": 3, "ytick.minor.size": 1.5, "ytick.minor.width": 0.6,
    "axes.formatter.use_mathtext": False, "lines.linewidth": 1.5, "lines.solid_capstyle": "round",
    "legend.frameon": False, "legend.handlelength": 2.0, "legend.columnspacing": 1.2,
    "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.dpi": 300, "figure.facecolor": "white",
}


def panel_label(ax, letter: str, x: float = -0.17, y: float = 1.0) -> None:
    """Bold lowercase panel letter at the top left of an axes, as in the manuscript's Figure 1."""
    ax.text(x, y, letter, transform=ax.transAxes, va="top", ha="left", fontsize=11, fontweight="bold")


def compute() -> dict[str, np.ndarray]:
    """Run both simulations and return everything the two figures draw."""
    import jax
    import jax.numpy as jnp

    from solver.gen_data.benjamin_feir_jcp09 import build_initial_conditions, deep_water_proxy_depth
    from solver.gen_data.jonswap_tma import (
        JonswapTmaParameters,
        ResolvedBand,
        build_jonswap_tma_initial_condition,
        jonswap_tma_spectrum,
    )
    from solver.gen_data.pipeline.dno_target import project_fixed_band
    from solver.solvers.dno_series_jax import build_grid, dno_series_eval
    from solver.solvers.time_integrator import State, make_solver_params, rollout

    def simulate(state, final_time, saved_dt, params):
        """Integrate with GL2 and return the saved eta, xi and times."""
        times = saved_dt * jnp.arange(int(final_time / saved_dt + 1.0e-9) + 1, dtype=jnp.float64)
        trajectory = jax.jit(lambda initial: rollout(
            initial, times, params, save_gxi=False, substeps_per_interval=round(saved_dt / DT), method="gl2_if",
            implicit_iterations=4, zero_mean_xi=True,
        ))(state)
        if not (np.isfinite(trajectory["eta"]).all() and np.isfinite(trajectory["xi"]).all()):
            raise FloatingPointError("simulation produced non-finite states")
        return trajectory["eta"], trajectory["xi"], np.asarray(times)

    def mode_weights(eta, xi, k, depth):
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

    with jax.enable_x64(True):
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
        for mode, label in BF_MODES:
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
        print(f"sea: depth {sea_depth:.4f}, H_s {height:.5f}, "
              f"H_s/(2h) {height / (2 * sea_depth):.3f} (paper cap 0.16), "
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
        mode_scale = scale[:, index]
        l2_weight, mb_weight = sea_l2[:, index], sea_mb[:, index]
        total_scale = mode_scale / mode_scale.mean()
        print(f"sea mode {index + 1}, t = {sea_t[window][0]:.2f} to {sea_t[-1]:.2f}: "
              f"S / mean S = {total_scale.min():.3f} to {total_scale.max():.3f}; "
              f"L2 weight {100 * l2_weight.min():.3f} to {100 * l2_weight.max():.2f}%, "
              f"MB weight {100 * mb_weight.min():.3f} to {100 * mb_weight.max():.3f}%")
        return {
            "x": np.asarray(x), "length": np.array(LENGTH),
            "bf_surfaces": np.stack([np.asarray(bf_eta[0]), np.asarray(bf_eta[bf_peak])]),
            "bf_snapshot_periods": np.array([bf_t[0], bf_t[bf_peak]]) / carrier_period,
            "bf_periods": bf_periods, "l2_percent": l2_percent, "mb_percent": mb_percent,
            "sea_mode": np.array(index + 1), "elapsed_periods": elapsed_periods,
            "neumann_part": q_power[:, index] / mode_scale.mean(), "total_scale": total_scale,
            "l2_weight": l2_weight, "mb_weight": mb_weight,
        }


def draw(d: dict[str, np.ndarray]) -> None:
    """Draw Figures 6 and 7 from the arrays that compute() returns."""
    x, length = d["x"], float(d["length"])
    bf_fig = plt.figure(figsize=(6.5, 3.05))
    rows = bf_fig.add_gridspec(2, 1, left=0.12, right=0.97, top=0.91, bottom=0.15,
                               hspace=0.63, height_ratios=(0.88, 1.12))
    snapshots = rows[0].subgridspec(1, 2, wspace=0.18)
    initial = bf_fig.add_subplot(snapshots[0])
    late = bf_fig.add_subplot(snapshots[1], sharex=initial, sharey=initial)
    elevation_limits = (-0.024, 0.024)
    for ax, surface, snapshot_time in zip((initial, late), d["bf_surfaces"], d["bf_snapshot_periods"], strict=True):
        # Shade the water below the surface, down to the bottom of the panel.
        ax.fill_between(x, surface, elevation_limits[0], color=SKY, alpha=0.15, lw=0)
        ax.plot(x, surface, color=BLUE, lw=1.2)
        ax.set(xlabel="$x$", xlim=(0, length), ylim=elevation_limits, yticks=(-0.02, 0, 0.02),
               xticks=(0, math.pi, length), xticklabels=("0", "π", "2π"))
        ax.set_title(f"$t/T_c = {snapshot_time:.1f}$", loc="left", fontsize=9, pad=3)
    initial.set_ylabel(r"Elevation $\eta$")
    late.tick_params(labelleft=False)
    panel_label(initial, "a", x=-0.26)

    weight_row = rows[1].subgridspec(1, 2, width_ratios=(0.61, 0.24), wspace=0)
    ax_b = bf_fig.add_subplot(weight_row[0])
    bf_periods, l2_percent = d["bf_periods"], d["l2_percent"]
    ax_b.plot(bf_periods, l2_percent, color=BLUE, label="Relative $L$²")
    ax_b.plot(bf_periods, d["mb_percent"], color=RED, ls="--", label="Mode-balanced")
    ax_b.scatter(bf_periods[[0, -1]], l2_percent[[0, -1]], s=12, color=BLUE, zorder=3, clip_on=False)
    for i, offset, align, digits in ((0, (5, -2), "left", 2), (-1, (-5, -9), "right", 0)):
        ax_b.annotate(f"{l2_percent[i]:.{digits}f}%", (bf_periods[i], l2_percent[i]), xytext=offset,
                      textcoords="offset points", color=BLUE, fontsize=8, ha=align, va="top")
    ax_b.set(xlabel=r"Elapsed time (carrier periods $T_c$)", ylabel="Weight (% of carrier)",
             xlim=(0, 100), xticks=(0, 25, 50, 75, 100), yscale="log", ylim=(0.095, 165),
             yticks=(0.1, 1, 10, 100), yticklabels=("0.1%", "1%", "10%", "100%"))
    ax_b.minorticks_off()
    ax_b.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    panel_label(ax_b, "b")

    sea_fig, (ax_c, ax_d) = plt.subplots(2, 1, sharex=True, figsize=(6.5, 2.95))
    sea_fig.subplots_adjust(left=0.12, right=0.73, top=0.96, bottom=0.16, hspace=0.34)
    elapsed, neumann_part, total_scale = d["elapsed_periods"], d["neumann_part"], d["total_scale"]
    ax_c.fill_between(elapsed, 0, neumann_part, facecolor=SKY, alpha=0.32, lw=0,
                      label=r"Neumann data $|\hat{q}_k|$²")
    ax_c.fill_between(elapsed, neumann_part, total_scale, facecolor=LIGHT, alpha=0.55, lw=0,
                      label=r"Elevation $\omega_k$² $|\hat{\eta}_k|$²")
    ax_c.plot(elapsed, neumann_part, color=BLUE, lw=0.9)
    ax_c.plot(elapsed, total_scale, color=INK, lw=1.3, label=r"Sum $S_k$")
    ax_c.set(ylabel="Scale / mean $S_k$", ylim=(0, 1.15), yticks=(0, 0.5, 1))
    handles, labels = ax_c.get_legend_handles_labels()
    ax_c.legend(handles[::-1], labels[::-1], loc="center left", bbox_to_anchor=(1.02, 0.5))
    ax_c.tick_params(axis="x", bottom=False)

    l2_weight, mb_weight = d["l2_weight"], d["mb_weight"]
    ax_d.plot(elapsed, l2_weight / l2_weight.mean(), color=BLUE, label="Relative $L$²")
    ax_d.plot(elapsed, mb_weight / mb_weight.mean(), color=RED, ls="--", label="Mode-balanced")
    ax_d.set(ylabel="Weight / mean weight", yticks=(0, 1, 2), ylim=(0, 2.5),
             xlabel=r"Elapsed time (peak periods $T_p$)", xlim=(0, 2.5), xticks=np.arange(0, 2.51, 0.5))
    ax_d.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
    for ax, panel in ((ax_c, "a"), (ax_d, "b")):
        panel_label(ax, panel)

    save(bf_fig, "mode-balance-weights-benjamin-feir")
    save(sea_fig, "mode-balance-weights-two-way-sea")


def mode_balance_weights(data: dict[str, np.ndarray] | None = None) -> None:
    """Run both simulations, unless their arrays are given, and save Figures 6 and 7."""
    data = compute() if data is None else data
    # Start from Matplotlib's defaults so the settings of style.py do not leak into these figures.
    with plt.style.context(["default", RC]):
        draw(data)
