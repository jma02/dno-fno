"""Surface profiles on a test-only family (hump, the shallow-water Gaussian humps released from rest, or focused, the
focused rogue-wave groups): the Craig-Sulem reference and the paper model superimposed at
six times, one figure per depth group. Humps use the median terminal error. Focused groups show the largest
M6 crest relative to initial significant wave height at each depth through T=50. Same zooms as
final-paper-plots/profile_snapshots.py. Focused waves use one vertical scale across times. The surrogate trajectories are cached
next to the panel; --plot-only redraws from the cache.

    uv run --no-sync final-paper-plots/held_out_profiles.py --family focused --gpu 0
    uv run --no-sync final-paper-plots/held_out_profiles.py --family hump --plot-only
"""
import argparse
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from style import AXIS, BLUE, GRID, INK, INK_2, MUTED, TEXT_WIDTH, error_label, plt  # noqa: E402

from scripts.held_out_figures import FOCUSED, HUMP, TAG, profile_cases, profile_snapshots  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--family", default="hump", choices=["hump", "focused"])
parser.add_argument("--gpu", default="1")
parser.add_argument("--plot-only", action="store_true")
args = parser.parse_args()
focused = args.family == "focused"

if not args.plot_only:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"  # as the panel scorer
    import jax
    import jax.numpy as jnp

    from scripts.benchmark_classical import classical_hat
    from scripts.classical_optimized import hero_network, optimized_rollout, pad_trunk
    from solver.evals.eval_suite import HELD_OUT_FAMILY_CONFIGS
    from solver.evals.model_rollout import load_run
    from solver.solvers import time_integrator as ti

    jax.config.update("jax_enable_x64", True)
    hero = pad_trunk(load_run(ROOT / f"outputs/c27_nested_b16_{TAG}", checkpoint="best_weight_ema",
                              checkpoint_dir=ROOT / f"outputs/jonswap_slope_panel_20261114/{TAG}_ckpts/epoch10"))
    panel = FOCUSED if focused else HUMP
    with np.load(panel / f"{args.family}_trajs.npz") as saved:
        grid = jnp.asarray(saved["times"])
        depths, eta, xi = saved["depths"], saved["truth_eta"][0], saved["truth_xi"][0]
    cfg = HELD_OUT_FAMILY_CONFIGS[args.family]
    stride = round(float(grid[1] - grid[0]) / 0.01)

    @jax.jit
    def predict(state: ti.State, depth: jax.Array) -> jax.Array:
        params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=1, pad_factor=1,
                                       filter_fraction=cfg.filter_fraction)
        predict_hat = partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024, order=1, pad_factor=1,
                              backend="interleaved_cufftdx", precision="fp64")
        return optimized_rollout(state, grid, params=params, substeps=stride, predict_hat=predict_hat,
                                 network=hero_network(hero, jnp.log(depth)), nnet=64)["eta"][:, 0]

    profiles = {}
    for group, i in profile_cases(args.family).items():
        state = ti.State(jnp.asarray(eta[i:i + 1]), jnp.asarray(xi[i:i + 1]))
        profiles[group] = np.asarray(predict(state, jnp.asarray(depths[i:i + 1])))
        if not np.isfinite(profiles[group]).all() or profiles[group].min() + depths[i] <= 0:
            raise ValueError(f"Invalid {group} rollout for case {i}")
    np.savez(panel / TAG / f"{args.family}_profiles.npz", **profiles)

x = 2 * np.pi * np.arange(1024) / 1024


def interpolant(profile: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The band-limited (Fourier) interpolant of a periodic 1024-point profile at arbitrary points."""
    coefficients = np.fft.rfft(profile) / profile.size
    coefficients[1:-1] *= 2
    return np.real(np.exp(1j * np.outer(points, np.arange(coefficients.size))) @ coefficients)


for group, (parameters, times, reference, surrogate) in profile_snapshots(args.family).items():
    fig, axes = plt.subplots(3, 2, figsize=(TEXT_WIDTH, 6.2), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.865 if focused else 0.892, bottom=0.065, hspace=0.3, wspace=0.2)
    for ax, t, truth, predicted in zip(axes.flat, times, reference, surrogate, strict=True):
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        ax.plot(x, truth, color=INK, lw=1.3, zorder=2)
        ax.plot(x, predicted, color=BLUE, lw=1.1, ls=(0, (3, 2)), zorder=3)
        event = "   highest M6 crest" if t == parameters.get("crest_t") else ""
        ax.set_title(rf"$t = {t:g}$" + event, loc="left", pad=3)
        error = error_label(float(np.linalg.norm(predicted - truth) / np.linalg.norm(truth)))
        ax.text(1, 1.0, "initial state" if t == 0 else rf"$e_\theta = {error}$", transform=ax.transAxes,
                ha="right", va="bottom", color=INK_2, fontsize=7.5)
        # Data in the lower 57% of each panel, the zoom above it.
        low, high = (reference.min(), reference.max()) if focused else (truth.min(), truth.max())
        span = high - low
        ax.set_ylim(low - 0.08 * span, high + 0.815 * span)
        ax.set_yticks([v for v in MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
                       if low - 1e-12 <= v <= high + 1e-12])
        ax.spines["left"].set_bounds(low, high)
        if t == 0:
            continue
        # Zoom on the largest pointwise gap, located on the band-limited interpolants within a grid cell of the
        # worst grid point, in a window narrow enough that the reference varies by at most 3 gaps across it.
        j = int(np.argmax(np.abs(predicted - truth)))
        fine = x[j] + np.linspace(-1, 1, 401) * (x[1] - x[0])
        gap = interpolant(predicted, fine) - interpolant(truth, fine)
        centre, worst = fine[np.argmax(np.abs(gap))], float(np.abs(gap).max())
        width = 8 * (x[1] - x[0])
        while True:
            window = centre + np.linspace(-0.5, 0.5, 200) * width
            a, b = interpolant(truth, window), interpolant(predicted, window)
            if np.ptp(a) <= 3 * worst:
                break
            width /= 2
        inset = ax.inset_axes((float(np.clip(centre / (2 * np.pi) - 0.15, 0.02, 0.68)), 0.6, 0.3, 0.28))
        inset.plot(window, a, color=INK, lw=1.3)
        inset.plot(window, b, color=BLUE, lw=1.1, ls=(0, (3, 2)))
        bottom, top = min(a.min(), b.min()), max(a.max(), b.max())
        inset.set(xlim=(window[0], window[-1]), ylim=(bottom - 0.3 * (top - bottom), top + 0.3 * (top - bottom)),
                  xticks=[], yticks=[])
        for spine in inset.spines.values():
            spine.set(visible=True, color=AXIS, linewidth=0.6)
        mantissa, exponent = f"{worst:.1e}".split("e")
        inset.text(0.5, 1.04, rf"$\|\eta_\theta - \eta\|_\infty ={mantissa}\times10^{{{int(exponent)}}}$",
                   transform=inset.transAxes, ha="center", va="bottom", color=INK_2, fontsize=6.5)
        ax.indicate_inset_zoom(inset, edgecolor=MUTED, linewidth=0.6, alpha=1)
        ax.plot(centre, interpolant(truth, np.array([centre]))[0], "o", ms=6, mfc="none", mec=MUTED, mew=0.8, zorder=4)
    for a in axes[:, 0]:
        a.set_ylabel(r"$\eta$", labelpad=2, y=0.58 / 1.895)
    for a in axes[-1]:
        a.set_xlim(0, 2 * np.pi)
        a.set_xticks(np.linspace(0, 2 * np.pi, 5), [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        a.set_xlabel(r"$x$", labelpad=1)
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.3, label=r"Craig–Sulem reference $\eta$ ($M = 6$)"),
                        Line2D([], [], color=BLUE, lw=1.1, ls=(0, (3, 2)), label=r"learned surrogate $\eta_\theta$")],
               loc="upper left", ncol=2, bbox_to_anchor=(0.065, 0.995))
    if focused:
        regime = "finite depth" if group == "finite" else "deep water"
        description = (rf"Focused wave group {parameters['case_id']}, {regime}, "
                       rf"$h = {parameters['depth']:.3g}$, $k_p = {parameters['peak_wavenumber']:.3g}$, "
                       rf"$k_p A = {parameters['peak_wavenumber'] * parameters['amplitude']:.2f}$, "
                       rf"linear focus $t_f = {parameters['focus_t']:.1f}$")
        fig.text(0.1, 0.918, parameters["crest_note"], color=INK_2, fontsize=7.5)
    else:
        description = (rf"Gaussian hump released from rest in shallow water, "
                       rf"$h = {parameters['depth']:.3g}$, $\sigma = {parameters['width']:.3g}$, "
                       rf"$A = {parameters['amplitude']:.3g}$")
    fig.text(0.1, 0.946, description, ha="left", va="center", color=INK_2, fontsize=7.5)
    out = Path(__file__).resolve().parent / "profiles" / f"{args.family}-profiles-{group}"
    fig.savefig(out.with_suffix(".pdf"), metadata={"CreationDate": None})
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
