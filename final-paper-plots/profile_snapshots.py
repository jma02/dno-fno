"""Surface profiles of the Craig-Sulem reference and the learned surrogate superimposed at six times, one figure per
family (after Fig. 2 of Mohaghegh et al., Applied Ocean Research 117, 2021).

Each family shows the s004 test case whose terminal error is the median of the paper model's 32 (the panel of
accuracy_vs_runtime.py). The reference is the FP64 pad-8 M6 trajectory of that panel; the surrogate is the same
rollout as the panel scorer (scripts/eval_classical_panel.py --hero-nnet 64), with every saved frame kept. After
t = 0, each panel carries a zoom on its largest pointwise gap, drawn from both profiles' Fourier interpolants. The
surrogate trajectories are cached next to the panel; --plot-only redraws from the cache.

    uv run --no-sync final-paper-plots/profile_snapshots.py --gpu 1

Add --severe for the event-selected examples. The 32-case M6 panels supply the Stokes wave with the
steepest face, the head-on Tanaka collision with the highest crest and the JONSWAP sea with the highest
crest. The Benjamin–Feir wave comes from the wider test split. Its envelope is the modulus of the
analytic signal restricted to the carrier band (modes 7–19 around carrier 13).
"""
import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from style import AXIS, BLUE, GRID, INK, INK_2, MUTED, TEXT_WIDTH, plt

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "outputs/test_panel_s004_32_T200"
TAG = "s004_c45_had0_normuon_fb_d384_e3_f32"
RUN = ROOT / f"outputs/c27_nested_b16_{TAG}"
CHECKPOINT = ROOT / f"outputs/jonswap_slope_panel_20261114/{TAG}_ckpts/epoch3"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"), ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP/TMA"))
TIMES = (0, 40, 80, 120, 160, 200)
# Panel index, display times, and the event labelled on each alternative figure.
# BF is a held-out simulation outside the 32-case panel, with carrier k=13.
SEVERE = {
    "stokes": (23, (0, 40, 80, 127.2, 160, 200), 127.2, "steepest face"),
    "tanaka": (3, (0, 0.8, 1.11, 1.6, 3.2, 200), 1.11, "peak collision"),
    "benjamin_feir": (0, (0, 40, 80, 120, 153.58, 200), 153.58, "peak envelope"),
    "jonswap_tma": (27, (0, 40, 80, 101.6, 160, 200), 101.6, "highest crest"),
}

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--gpu", default="1")
parser.add_argument("--plot-only", action="store_true")
parser.add_argument("--severe", action="store_true")
args = parser.parse_args()
suffix = "-severe" if args.severe else ""
cache = PANEL / TAG / f"profile_snapshots{suffix}.npz"
cases = {}
archives = {family: PANEL / f"{family}_trajs.npz" for family, _ in FAMILIES}
for family, _ in FAMILIES:
    if args.severe:
        cases[family] = SEVERE[family][0]
        continue
    errors = json.loads((PANEL / TAG / f"{family}.json").read_text())["orders"]["hero"]["terminal_eta_errors"]
    cases[family] = int(np.argsort(errors)[len(errors) // 2])
if args.severe:
    archives["benjamin_feir"] = PANEL / TAG / "bf_profile_3711768.npz"

if not args.plot_only:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"  # as the panel scorer
    sys.path.insert(0, str(ROOT))
    import jax
    import jax.numpy as jnp

    from scripts.benchmark_classical import classical_hat
    from scripts.classical_optimized import hero_network, optimized_rollout, pad_trunk
    from solver.evals.eval_suite import FAMILY_CONFIGS
    from solver.evals.model_rollout import load_run
    from solver.solvers import time_integrator as ti

    jax.config.update("jax_enable_x64", True)
    hero = pad_trunk(load_run(RUN, checkpoint="best_weight_ema", checkpoint_dir=CHECKPOINT))
    if args.severe and not archives["benjamin_feir"].exists():
        source = ROOT / "outputs/dataset_s004_20261202/arrays"
        row = 8760000  # frame zero of held-out simulation 3711768
        depth = np.load(source / "depth.npy", mmap_mode="r")[row:row + 1].astype(float)
        state = ti.State(*(jnp.asarray(np.load(source / f"{field}.npy", mmap_mode="r")[row:row + 1], dtype=jnp.float64)
                           for field in ("eta", "xi")))
        times = jnp.arange(251) * 0.8
        params = ti.make_solver_params(1024, 2 * np.pi, jnp.asarray(depth[:, None]), dno_order=6, pad_factor=8,
                                       filter_fraction=FAMILY_CONFIGS["benjamin_feir"].filter_fraction)
        truth = ti.rollout(state, times, params, save_gxi=False, substeps_per_interval=80,
                           method="gl2_if", implicit_iterations=4, zero_mean_xi=True)
        np.savez(archives["benjamin_feir"], times=times, depths=depth, simulation_ids=[3711768],
                 truth_eta=truth["eta"], truth_xi=truth["xi"])
    surrogate = {}
    for family, _ in FAMILIES:
        case = cases[family]
        with np.load(archives[family]) as saved:
            times = jnp.asarray(saved["times"][:251])
            ref = ti.State(*(saved[key][:, case:case + 1] for key in ("truth_eta", "truth_xi")))
            state = ti.State(*(jnp.asarray(field[0]) for field in ref))
            depth = jnp.asarray(saved["depths"][case:case + 1])
        params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=1, pad_factor=1,
                                       filter_fraction=FAMILY_CONFIGS[family].filter_fraction)
        predict_hat = partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024, order=1, pad_factor=1,
                              backend="interleaved_cufftdx", precision="fp64")
        advance = partial(optimized_rollout, params=params, predict_hat=predict_hat,
                          network=hero_network(hero, jnp.log(depth)), nnet=64)
        model = advance(state, times, substeps=80)
        surrogate[family] = np.asarray(model["eta"][:, 0])
        if args.severe:
            # Continue each trajectory from its own last saved state if the event lies between frames.
            steps = np.rint(np.asarray(times) * 100).astype(int)
            for t in SEVERE[family][1]:
                step = round(t * 100)
                i = steps.searchsorted(step, side="right") - 1
                n = int(step - steps[i])
                if n:
                    interval = jnp.asarray([steps[i], step]) / 100
                    local = advance(ti.State(model["eta"][i], model["xi"][i]), interval, substeps=n)
                    params6 = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=6, pad_factor=8,
                                                    filter_fraction=FAMILY_CONFIGS[family].filter_fraction)
                    local_ref = ti.rollout(ti.State(*(jnp.asarray(field[i]) for field in ref)), interval, params6,
                                           save_gxi=False, substeps_per_interval=n, implicit_iterations=4,
                                           zero_mean_xi=True, method="gl2_if")
                    surrogate[f"{family}_{step}"] = np.stack([local_ref["eta"][-1, 0], local["eta"][-1, 0]])
    np.savez(cache, **surrogate)

surrogate = dict(np.load(cache))
x = 2 * np.pi * np.arange(1024) / 1024


def interpolant(profile: np.ndarray, points: np.ndarray) -> np.ndarray:
    """The band-limited (Fourier) interpolant of a periodic 1024-point profile at arbitrary points."""
    coefficients = np.fft.rfft(profile) / profile.size
    coefficients[1:-1] *= 2
    return np.real(np.exp(1j * np.outer(points, np.arange(coefficients.size))) @ coefficients)


for family, title in FAMILIES:
    case = cases[family]
    display_times = SEVERE[family][1] if args.severe else TIMES
    with np.load(archives[family]) as saved:
        saved_times = saved["times"]
        frames = [int(np.argmin(np.abs(saved_times - t))) for t in display_times]
        reference = np.asarray(saved["truth_eta"][frames, case])
        depth = float(saved["depths"][case])
    model = surrogate[family][frames]
    if args.severe:
        for i, (t, frame) in enumerate(zip(display_times, frames, strict=True)):
            if round(100 * saved_times[frame]) != round(100 * t):
                reference[i], model[i] = surrogate[f"{family}_{round(100 * t)}"]
    envelope = None
    if args.severe and family == "benjamin_feir":
        carrier = np.fft.rfft(reference)
        k = np.arange(carrier.shape[-1])
        envelope = np.abs(np.fft.ifft(2 * carrier * ((7 <= k) & (k <= 19)), n=x.size))
    low, high = reference.min(), reference.max()
    if args.severe:
        low, high = min(low, model.min()), max(high, model.max())
    if envelope is not None:
        high = max(high, envelope.max())
    span = high - low
    fig, axes = plt.subplots(3, 2, figsize=(TEXT_WIDTH, 4.8 if args.severe else 6.2), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.095, right=0.99, top=0.84 if args.severe else 0.925, bottom=0.08 if args.severe else 0.065,
                        hspace=0.48 if args.severe else 0.3, wspace=0.08)
    for i, (ax, t, truth, predicted) in enumerate(zip(axes.flat, display_times, reference, model, strict=True)):
        ax.axhline(0, color=GRID, lw=0.6, zorder=0)
        if envelope is not None:
            ax.plot(x, envelope[i], color=MUTED, lw=0.9, ls=":")
        ax.plot(x, truth, color=INK, lw=1.3, zorder=2)
        ax.plot(x, predicted, color=BLUE, lw=1.1, ls=(0, (3, 2)), zorder=3)
        event = f"   {SEVERE[family][3]}" if args.severe and t == SEVERE[family][2] else ""
        ax.set_title(rf"$t = {t:g}$" + event, loc="left", pad=3)
        error = np.linalg.norm(predicted - truth) / np.linalg.norm(truth)
        label = rf"$e_\theta = {100 * error:.2g}\%$"
        if args.severe:
            percent = np.format_float_positional(100 * error, precision=2, fractional=False, trim="-")
            label = rf"rel. $L^2$ error {percent}%"
        ax.text(1, 1.0, "initial state" if t == 0 else label, transform=ax.transAxes,
                ha="right", va="bottom", color=INK_2, fontsize=7.5)
        if t == 0 or args.severe:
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
        inset.text(0.5, 1.04, rf"$\|\eta_\theta - \eta\|_\infty ={mantissa}\times10^{{{int(exponent)}}}$", transform=inset.transAxes,
                   ha="center", va="bottom", color=INK_2, fontsize=6.5)
        ax.indicate_inset_zoom(inset, edgecolor=MUTED, linewidth=0.6, alpha=1)
        ax.plot(centre, interpolant(truth, np.array([centre]))[0], "o", ms=6, mfc="none", mec=MUTED, mew=0.8, zorder=4)
    # Data in the lower 57% of each panel, the zooms above it.
    axes[0, 0].set_ylim(low - 0.08 * span, high + (0.09 if args.severe else 0.815) * span)
    axes[0, 0].set_yticks([v for v in MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
                           if low - 1e-12 <= v <= high + 1e-12])
    for a in axes.flat:
        a.spines["left"].set_bounds(low, high)
    for a in axes[:, 0]:
        a.set_ylabel(r"$\eta$", labelpad=2, y=0.5 if args.severe else 0.58 / 1.895)
    for a in axes[-1]:
        a.set_xlim(0, 2 * np.pi)
        a.set_xticks(np.linspace(0, 2 * np.pi, 5), [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        a.set_xlabel(r"$x$", labelpad=1)
    handles = [
        Line2D([], [], color=INK, lw=1.3, label=r"Craig–Sulem reference $\eta$ ($M = 6$)"),
        Line2D([], [], color=BLUE, lw=1.1, ls=(0, (3, 2)), label=r"learned surrogate $\eta_\theta$"),
    ]
    if envelope is not None:
        handles.append(Line2D([], [], color=MUTED, lw=0.9, ls=":", label="M6 carrier envelope"))
    fig.legend(handles=handles, loc="upper left", ncol=len(handles),
               bbox_to_anchor=(0.075 if args.severe else 0.065, 0.947 if args.severe else 0.995))
    if args.severe:
        description = {"tanaka": "Head-on solitary-wave collision", "benjamin_feir": "Wave-packet focusing",
                       "stokes": "Steep travelling wave", "jonswap_tma": "Extreme crest"}
        fig.text(0.095, 0.965, f"{title}   ·   {description[family]}", va="center", fontsize=10.5)
        fig.text(0.99, 0.965, rf"$h = {depth:.3g}$", ha="right", va="center", color=INK_2)
    else:
        fig.text(0.99, 0.975, f"{title}, test case of median error, $h = {depth:.3g}$", ha="right", va="center",
                 color=INK_2, fontsize=7.5)
    out = Path(__file__).resolve().parent / f"profile-snapshots-{family.replace('_', '-')}{suffix}"
    fig.savefig(out.with_suffix(".pdf"))
    fig.savefig(out.with_suffix(".png"))
    plt.close(fig)
