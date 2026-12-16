"""Mean relative error of eta and Hamiltonian drift on the 128 s004 test cases per family:
epoch-10 fb_d384 weight EMA (128-channel Ada kernel) and orders M1-M5.

Same rollouts as the panel scorer (scripts/eval_classical_panel.py --optimized, one case at a time) against the pad-8
M6 reference archives, keeping every saved frame. The Hamiltonian H = (xi G(eta) xi + eta^2) / 2, integrated over the
domain, uses the reference operator (order 6, 8x padding) on every trajectory, rather than each method's own
operator. The per-frame results are cached next to the panel, and methods already in the cache are skipped.

    uv run --no-sync final-paper-plots/error_vs_time.py --plot-only
"""
import argparse
import os
import sys
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.held_out_figures import TAG as PAPER, TEST_PANEL, test_histories  # noqa: E402

PANEL = ROOT / "outputs/jonswap_slope_panel_20261114"  # checkpoints
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"), ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP/TMA"))
METHODS = (PAPER, 3, 1, 2, 4, 5)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--gpu", default="1")
parser.add_argument("--plot-only", action="store_true")
parser.add_argument("--score-family", choices=[family for family, _ in FAMILIES],
                    help="Save one family's histories separately without updating any paper figures.")
parser.add_argument("--reference", type=Path, default=TEST_PANEL, help="Reference trajectories and per-family histories.")
parser.add_argument("--ema-run", type=Path, help="Score this run's exported EMA against a completed panel.")
args = parser.parse_args()
if args.score_family and args.plot_only:
    parser.error("--score-family computes trajectories and cannot be used with --plot-only")
if args.ema_run and not args.score_family:
    parser.error("--ema-run requires --score-family")

if not args.plot_only:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_autotune_level=0"  # match panel scorer
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")  # the per-case executables outgrow a shared GPU under BFC
    import jax
    import jax.numpy as jnp

    from scripts.benchmark_classical import classical_hat
    from scripts.classical_optimized import hero_network, optimized_rollout, pad_trunk
    from solver.evals.eval_suite import FAMILY_CONFIGS
    from solver.evals.model_rollout import load_run
    from solver.solvers import time_integrator as ti
    from solver.solvers.dno_series_jax import _dno_series_hat

    jax.config.update("jax_enable_x64", True)

    @jax.jit
    def drift(eta: jax.Array, xi: jax.Array, depth: jax.Array) -> jax.Array:
        """Relative drift for one trajectory, evaluating pad-8 M6 on its own eta and xi at every frame."""
        exact = ti.make_solver_params(1024, 2 * np.pi, depth, dno_order=6, pad_factor=8)
        gxi = jnp.fft.irfft(_dno_series_hat(jnp.fft.rfft(eta), jnp.fft.rfft(xi), exact.k[:513], exact.g0[..., :513],
                                            nx=1024, order=6, pad_factor=8), n=1024)
        energy = 0.5 * jnp.sum(xi * gxi + eta ** 2, axis=-1)
        return energy / energy[:1] - 1

    if args.ema_run:
        hero = pad_trunk(load_run(args.ema_run, checkpoint="weight_ema"))
        print(f"Scoring {args.ema_run} EMA epoch {hero.epoch}", flush=True)
    else:
        hero = pad_trunk(load_run(ROOT / f"outputs/c27_nested_b16_{PAPER}", checkpoint="best_weight_ema",
                                  checkpoint_dir=PANEL / f"{PAPER}_ckpts/epoch10"))
    for family, _ in FAMILIES:
        if args.score_family and family != args.score_family:
            continue
        cache = args.reference / f"{family}_histories.npz"
        if args.ema_run:
            # Keep the reference and classical histories, leaving the paper model's archive untouched.
            with np.load(cache) as source:
                data = {k: source[k] for k in source.files if not k.startswith(f"{family}_{PAPER}")}
            cache = args.ema_run / args.reference.name / cache.name
            cache.parent.mkdir(parents=True, exist_ok=True)
        else:
            data = dict(np.load(cache)) if cache.exists() else {}
        with np.load(args.reference / f"{family}_trajs.npz") as saved:
            times, depths, truth, truth_xi = saved["times"], saved["depths"], saved["truth_eta"], saved["truth_xi"]
        initial = ti.State(eta=jnp.asarray(truth[0]), xi=jnp.asarray(truth_xi[0]))
        if f"{family}_reference_energy" not in data:
            data[f"{family}_reference_energy"] = np.stack([
                np.asarray(drift(jnp.asarray(truth[:, i]), jnp.asarray(truth_xi[:, i]), jnp.asarray(h)))
                for i, h in enumerate(depths)], axis=1)
        substeps = round(float(times[1] - times[0]) / 0.01)
        for method in (("ema",) if args.ema_run else METHODS):
            if f"{family}_{method}_energy" in data:
                continue
            series = method if isinstance(method, int) else 1

            @jax.jit
            def case_rollout(state: ti.State, depth: jax.Array) -> tuple[jax.Array, jax.Array]:
                params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=series, pad_factor=1,
                                               filter_fraction=FAMILY_CONFIGS[family].filter_fraction)
                # As in the panel scorer, depth is traced; the saved-frame Gxi is not used for either metric.
                predict = partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024, order=series,
                                  pad_factor=1, backend="interleaved_cufftdx", precision="fp64")
                network = hero_network(hero, jnp.log(depth)) if isinstance(method, str) else None
                result = optimized_rollout(state, times, params=params, substeps=substeps, predict_hat=predict,
                                           network=network, nnet=64)
                return result["eta"][:, 0], result["xi"][:, 0]

            errors, drifts, valid = [], [], []
            for case, h in enumerate(depths):
                print(f"{family} {method}: case {case + 1}/{len(depths)}", flush=True)
                state = ti.State(initial.eta[case:case + 1], initial.xi[case:case + 1])
                eta, xi = case_rollout(state, jnp.asarray(depths[case:case + 1]))
                actual = truth[:, case]
                surface = np.asarray(eta)
                errors.append(np.linalg.norm(surface - actual, axis=-1) / np.linalg.norm(actual, axis=-1))
                valid.append(np.isfinite(surface).all() and np.isfinite(np.asarray(xi)).all() and surface.min() > -h)
                drifts.append(np.asarray(drift(eta, xi, jnp.asarray(h))))
            data[f"{family}_{method}"] = np.stack(errors, axis=1)
            data[f"{family}_{method}_energy"] = np.stack(drifts, axis=1)
            data[f"{family}_{method}_valid"] = np.asarray(valid)
            data["times"] = times
            temp = cache.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **data)
            temp.replace(cache)

if args.score_family:
    sys.exit(0)

from style import BLUE, GRID, INK, INK_2, MUTED, TEXT_WIDTH, plt  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, LogLocator, NullLocator  # noqa: E402

# The first frame is the initial condition, where every error and drift is zero.
data = test_histories(FAMILIES, args.reference)
plot_times = data["times"][1:]
GREENS = ("#749a86", "#598872", "#38745a", "#245f48", "#124633")  # M = 1 ... 5, light to dark
DASHED = (0, (2.6, 1.8))
halo = [patheffects.withStroke(linewidth=3.2, foreground="white")]
for name, suffix, ylabel, reference in (
        ("error-vs-time", "", r"mean relative error of $\eta$", False),
        ("hamiltonian-drift", "_energy", r"mean $|H(t) - H(0)|\,/\,H(0)$", True)):
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.3), sharex=True)
    fig.subplots_adjust(left=0.085, right=0.925, top=0.875, bottom=0.095, hspace=0.34, wspace=0.3)
    for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
        curves: list[tuple[str, np.ndarray, dict[str, Any]]] = [
            (str(order), data[f"{family}_{order}{suffix}"], dict(color=color, lw=0.9))
            for order, color in zip(range(1, 6), GREENS, strict=True)]
        if reference:
            curves.append(("M6", data[f"{family}_reference_energy"], dict(color=MUTED, lw=0.9, ls=DASHED)))
        curves.append((r"$G_\theta$", data[f"{family}_{PAPER}{suffix}"],
                       dict(color=BLUE, lw=1.7, path_effects=halo, zorder=4)))
        curves = [(label, np.abs(values[1:]).mean(axis=1), style) for label, values, style in curves]
        for _, mean, style in curves:
            ax.plot(plot_times, mean, solid_capstyle="butt", **style)
        low, high = np.log10([min(mean[mean > 0].min() for _, mean, _ in curves),
                              max(mean.max() for _, mean, _ in curves)])
        ax.set(xlim=(0, plot_times[-1]), yscale="log", ylim=(10 ** (low - 0.06 * (high - low)), 10 ** (high + 0.06 * (high - low))))
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_locator(FixedLocator([0, 50, 100, 150, 200]))
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", pad=4, fontsize=9.5, color=INK)
        # Separate the end labels in log space and connect each to its value at T=200.
        bottom, top = np.log10(ax.get_ylim())
        gap = 0.1 * (top - bottom)
        ends = sorted((float(np.log10(mean[-1])), i) for i, (_, mean, _) in enumerate(curves))
        placed = [ends[0][0]]
        for level, _ in ends[1:]:
            placed.append(max(level, placed[-1] + gap))
        overflow = placed[-1] - (top - 0.02 * (top - bottom))
        placed = [y - max(overflow, 0) for y in placed]
        for j in range(len(placed) - 2, -1, -1):
            placed[j] = min(placed[j], placed[j + 1] - gap)
        for (level, i), y in zip(ends, placed, strict=True):
            label, _, style = curves[i]
            ax.annotate(label, xy=(plot_times[-1], 10 ** level), xytext=(1.04, 10 ** y),
                        textcoords=("axes fraction", "data"), va="center", ha="left", fontsize=7,
                        color=INK if style["color"] == BLUE else INK_2, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-", color="#b9b8b0", lw=0.45, shrinkA=1, shrinkB=1.5))
    fig.supxlabel("$t$", fontsize=8.5, y=0.015)
    fig.supylabel(ylabel, fontsize=8.5, x=0.012)
    handles = [Line2D([], [], color=BLUE, lw=1.7), tuple(Line2D([], [], color=c, lw=1.4) for c in GREENS)]
    labels = [r"learned surrogate $G_\theta$", r"Craig–Sulem series of order $M$"]
    if reference:
        handles.append(Line2D([], [], color=MUTED, lw=0.9, ls=DASHED))
        labels.append("M6 reference trajectories")
    fig.legend(handles, labels, loc="upper center", ncol=len(handles), handlelength=2.4, columnspacing=1.8,
               bbox_to_anchor=(0.5, 0.99), handler_map={tuple: HandlerTuple(ndivide=None, pad=0)})
    for extension in ("pdf", "png"):
        fig.savefig(Path(__file__).resolve().parent / f"{name}.{extension}",
                    metadata={"CreationDate": None} if extension == "pdf" else None)
    for family, _ in FAMILIES:
        print(name, family, " ".join(f"{method}: {np.abs(data[f'{family}_{method}{suffix}'][-1]).mean():.3g}"
                                     for method in METHODS))
