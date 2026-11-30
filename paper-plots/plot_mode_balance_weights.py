"""Mode weights of the data loss and the mode-balanced loss along one Benjamin--Feir trajectory.

One deep-water Benjamin--Feir simulation (JCP09 eq. 33 with the project carrier) at the paper's settings:
N = 1024 on [0, 2 pi), band K = 128, Craig--Sulem order M = 6, GL2 with dt = 0.01 and four fixed-point iterations,
for 100 linear carrier periods. Carrier mode 10, sideband offset 2, steepness 0.10 (beta = 1/sqrt(2), the most
unstable sideband pair) and sideband ratio 0.07.

For every saved state the label q = G(eta) xi is recomputed at M = 6 and projected onto |k| <= K. The figure plots,
for the carrier and the two sidebands, the weight of each mode in L_L2 (its share of ||q||^2) and in L_MB
(w_k / sum_j w_j with w_k = S_k / (S_k + 1e-4 S_max), S_k = |q_k|^2 + omega_k^2 |eta_k|^2).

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

from solver.gen_data.benjamin_feir_jcp09 import build_initial_conditions, deep_water_proxy_depth  # noqa: E402
from solver.gen_data.pipeline.dno_target import project_fixed_band  # noqa: E402
from solver.solvers.dno_series_jax import build_grid, dno_series_eval  # noqa: E402
from solver.solvers.time_integrator import State, make_solver_params, rollout  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper-plots/figures"
NX, LENGTH, GRAVITY, BAND, ORDER, PAD = 1024, 2.0 * math.pi, 1.0, 128, 6, 2
DT, SUBSTEPS = 0.01, 40
CARRIER, OFFSET, STEEPNESS, RATIO = 10, 2, 0.10, 0.07
MODES = ((CARRIER, "carrier", "#2a78d6"), (CARRIER - OFFSET, "lower sideband", "#eb6834"),
         (CARRIER + OFFSET, "upper sideband", "#1f9e6f"))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true", help="Use GPU instead of CPU.")
    parser.add_argument("--output-name", default="mode-balance-weights")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cuda" if args.gpu else "cpu")

    depth = deep_water_proxy_depth(LENGTH)
    x, k = build_grid(NX, LENGTH)
    eta0, xi0 = build_initial_conditions(
        x=x, carrier_modes=np.array([CARRIER]), sideband_offsets=np.array([OFFSET]),
        carrier_steepnesses=np.array([STEEPNESS]), perturbation_ratios=np.array([RATIO]),
        translations=np.array([0.0]), length=LENGTH, gravity=GRAVITY,
    )
    eta0 = project_fixed_band(eta0[0], k, maximum_wavenumber=BAND)
    xi0 = project_fixed_band(xi0[0], k, maximum_wavenumber=BAND)
    initial = State(eta=eta0, xi=xi0 - jnp.mean(xi0))

    final_time = 100 * 2.0 * math.pi / math.sqrt(GRAVITY * CARRIER)
    frames = int(final_time / (DT * SUBSTEPS))
    times = DT * SUBSTEPS * jnp.arange(frames + 1, dtype=jnp.float64)
    # filter_fraction is the band as a fraction of the Nyquist wavenumber NX / 2.
    params = make_solver_params(NX, LENGTH, depth, gravity=GRAVITY, dno_order=ORDER, pad_factor=PAD,
                                filter_fraction=BAND / (NX // 2))
    trajectory = jax.jit(lambda state: rollout(
        state, times, params, save_gxi=False, substeps_per_interval=SUBSTEPS, method="gl2_if",
        implicit_iterations=4, zero_mean_xi=True,
    ))(initial)
    eta, xi = trajectory["eta"], trajectory["xi"]
    q = project_fixed_band(dno_series_eval(eta, xi, k, depth, ORDER, pad_factor=PAD), k, maximum_wavenumber=BAND)

    band = slice(1, BAND + 1)
    q_hat = np.abs(np.fft.rfft(np.asarray(q), axis=-1)[:, band]) ** 2
    eta_hat = np.abs(np.fft.rfft(np.asarray(eta), axis=-1)[:, band]) ** 2
    wavenumbers = np.arange(1, BAND + 1, dtype=np.float64) * (2.0 * math.pi / LENGTH)
    omega2 = GRAVITY * wavenumbers * np.tanh(wavenumbers * depth)
    scale = q_hat + omega2 * eta_hat
    l2_weight = q_hat / q_hat.sum(-1, keepdims=True)
    activity = scale / (scale + 1.0e-4 * scale.max(-1, keepdims=True))
    mb_weight = activity / activity.sum(-1, keepdims=True)

    t = np.asarray(times)
    for mode, label, _ in MODES:
        print(f"{label} (k = {mode}): L2 weight {100 * l2_weight[0, mode - 1]:.2f}% at t = 0, "
              f"max {100 * l2_weight[:, mode - 1].max():.1f}% at t = {t[l2_weight[:, mode - 1].argmax()]:.1f}; "
              f"MB weight {100 * mb_weight[0, mode - 1]:.2f}% at t = 0, max {100 * mb_weight[:, mode - 1].max():.2f}%")
    print(f"active modes (w_k > 1/2): {int((activity[0] > 0.5).sum())} at t = 0, {int((activity[-1] > 0.5).sum())} "
          f"at t = {t[-1]:.1f}; final time {final_time:.2f}, frames {frames + 1}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
        "xtick.color": "#59616a", "ytick.color": "#59616a",
    })
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    fig.subplots_adjust(left=0.11, right=0.98, top=0.95, bottom=0.15)
    for mode, label, color in MODES:
        ax.plot(t, 100 * l2_weight[:, mode - 1], color=color, lw=1.6, label=f"{label}, $\\mathcal{{L}}_{{L^2}}$")
        ax.plot(t, 100 * mb_weight[:, mode - 1], color=color, lw=1.6, ls="--",
                label=f"{label}, $\\mathcal{{L}}_{{\\mathrm{{MB}}}}$")
    ax.set_yscale("log")
    ax.set_xlim(0.0, t[-1])
    ax.set_xlabel("$t$")
    ax.set_ylabel("weight of mode (%)")
    ax.grid(True, which="major")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / args.output_name
    for extension in ("pdf", "png"):
        fig.savefig(f"{stem}.{extension}", dpi=180, facecolor="white")
    print(f"wrote {stem}.pdf")
