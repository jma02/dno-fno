"""Relative error of eta against time for the learned surrogate on the 32 panel cases of each family.

Same rollout as the panel scorer (scripts/eval_classical_panel.py, optimized kernel, one case at a time) against the
M6 reference archives, keeping every saved frame. The per-frame errors are cached next to the panel.

    uv run --no-sync temp-paper-plots/hero_error_vs_time.py --gpu 1
"""
import argparse
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "outputs/jonswap_slope_panel_20261114"
FAMILIES = (("stokes", "Stokes"), ("tanaka", "Tanaka"), ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP/TMA"))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--epoch", type=int, default=45)
parser.add_argument("--gpu", default="1")
parser.add_argument("--plot-only", action="store_true")
args = parser.parse_args()
cache = PANEL / f"error_vs_time_epoch{args.epoch}.npz"

if not args.plot_only:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path.insert(0, str(ROOT))
    import jax
    import jax.numpy as jnp

    from scripts.benchmark_dno_fusion import build_variant
    from scripts.classical_optimized import HERO, hero_network, optimized_rollout
    from solver.evals.eval_suite import FAMILY_CONFIGS
    from solver.evals.model_rollout import load_run
    from solver.solvers import time_integrator as ti

    hero = load_run(ROOT / "outputs/c27_nested_b16_jonswap_slope_20261114", checkpoint="best_weight_ema",
                    checkpoint_dir=PANEL / f"retrain_ckpts/epoch{args.epoch}")
    errors = {}
    for family, _ in FAMILIES:
        with np.load(PANEL / f"reference_four_T200/{family}_trajs.npz") as saved:
            times, depths, truth = saved["times"], saved["depths"], saved["truth_eta"]
            initial = ti.State(eta=jnp.asarray(truth[0]), xi=jnp.asarray(saved["truth_xi"][0]))
        substeps = round(float(times[1] - times[0]) / 0.01)
        eta = []
        for case in range(depths.shape[0]):
            print(f"{family}: case {case + 1}/{depths.shape[0]}", flush=True)
            depth = jnp.asarray(depths[case:case + 1])
            params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None], dno_order=1, pad_factor=1,
                                           filter_fraction=FAMILY_CONFIGS[family].filter_fraction)
            kernel = dict(predict_hat=build_variant(hero, jnp.log(depth), 1024, HERO, fft_ept=8,
                                                    solver_g0=params.g0[..., :513]),
                          network=hero_network(hero, jnp.log(depth)), nnet=64)
            state = ti.State(initial.eta[case:case + 1], initial.xi[case:case + 1])
            eta.append(np.asarray(jax.jit(partial(optimized_rollout, params=params, substeps=substeps, **kernel))(
                state, jnp.asarray(times))["eta"][:, 0]))
        eta = np.stack(eta, axis=1)
        with np.errstate(invalid="ignore", over="ignore"):
            errors[family] = np.linalg.norm(eta - truth, axis=-1) / np.linalg.norm(truth, axis=-1)
        errors[f"{family}_finite"] = np.isfinite(eta).all(axis=(0, 2)) & ((eta + depths[:, None]).min(axis=(0, 2)) > 0)
    np.savez_compressed(cache, times=times, epoch=hero.epoch, **errors)

sys.path.insert(0, str(ROOT / "final-paper-plots"))
from style import BLUE, INK_2, TEXT_WIDTH, plt  # noqa: E402

with np.load(cache) as saved:
    data = dict(saved)
# The first frame is the initial condition, where the error is zero.
times = data["times"][1:]
data = {key: value[1:] if value.ndim == 2 else value for key, value in data.items()}
fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.0), sharex=True)
fig.subplots_adjust(left=0.08, right=0.985, top=0.88, bottom=0.1, hspace=0.3, wspace=0.2)
for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
    finite = data[f"{family}_finite"]
    error = 100 * data[family][:, finite]
    ax.plot(times, error, color=BLUE, alpha=0.15, lw=0.5)
    ax.plot(times, error.mean(axis=1), color=BLUE, lw=1.6)
    ax.plot(times, np.median(error, axis=1), color=INK_2, lw=1.1, ls=(0, (3, 2)))
    ax.set_title(title + ("" if finite.all() else f" ({finite.sum()}/{finite.size} finite)"), loc="left", pad=3)
    ax.set(xlim=(0, times[-1]), yscale="log")
fig.supxlabel("$t$", fontsize=8.5, y=0.015)
fig.supylabel(r"relative error of $\eta$ (%)", fontsize=8.5, x=0.012)
fig.legend(handles=[plt.Line2D([], [], color=BLUE, lw=1.6, label="mean over 32 cases"),
                    plt.Line2D([], [], color=INK_2, lw=1.1, ls=(0, (3, 2)), label="median"),
                    plt.Line2D([], [], color=BLUE, alpha=0.3, lw=0.8, label="single case")],
           loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.995))
out = Path(__file__).resolve().parent / "hero-error-vs-time"
for extension in ("pdf", "png"):
    fig.savefig(out.with_suffix(f".{extension}"))
for family, _ in FAMILIES:
    error = 100 * data[family][:, data[f"{family}_finite"]]
    print(f"{family}: mean at T={times[-1]:g} {error[-1].mean():.4f}%, median {np.median(error[-1]):.4f}%")
