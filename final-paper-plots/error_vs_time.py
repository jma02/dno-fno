"""Mean relative error of eta and drift of the Hamiltonian against time over the 32 panel cases of each family:
learned surrogate and orders M1-M5.

Same rollouts as the panel scorer (scripts/eval_classical_panel.py --optimized, one case at a time) against the pad-8
M6 reference archives, keeping every saved frame. The Hamiltonian H = (xi G(eta) xi + eta^2) / 2, integrated over the
domain, uses the exact operator (order 6, 8x padding) on every trajectory, so it measures the physical energy of
the computed solution, not the energy each method conserves with its own operator. The per-frame results are cached
next to the panel, and methods already in the cache are skipped. SURROGATES lists every learned surrogate kept in
the cache (the paper model and the loss ablations); the figures show PAPER.

    uv run --no-sync final-paper-plots/error_vs_time.py --gpu 1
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
SURROGATES = {  # cache key: (run, full-state checkpoint directory); the weight EMA is evaluated
    "epoch45": (ROOT / "outputs/c27_nested_b16_jonswap_slope_20261114", PANEL / "retrain_ckpts/epoch45"),
    "carbs_045": (ROOT / "outputs/c27_nested_b16_carbs_045", PANEL / "carbs_045_ckpts/epoch1"),
    "x2_c45_had0": (ROOT / "outputs/c27_nested_b16_x2_c45_had0", PANEL / "x2_c45_had0_ckpts/epoch1"),
    "x2_c45_roll0": (ROOT / "outputs/c27_nested_b16_x2_c45_roll0", PANEL / "x2_c45_roll0_ckpts/epoch1"),
    "x2_c45_mb0": (ROOT / "outputs/c27_nested_b16_x2_c45_mb0", PANEL / "x2_c45_mb0_ckpts/epoch1"),
    "x2_c45_3ep": (ROOT / "outputs/c27_nested_b16_x2_c45_3ep", PANEL / "x2_c45_3ep_ckpts/epoch3"),
    "x2_c45_ts0": (ROOT / "outputs/c27_nested_b16_x2_c45_ts0", PANEL / "x2_c45_ts0_ckpts/epoch1"),
}
PAPER = "carbs_045"
METHODS = (*SURROGATES, 1, 2, 3, 4, 5)

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--gpu", default="1")
parser.add_argument("--plot-only", action="store_true")
args = parser.parse_args()
cache = PANEL / "error_vs_time.npz"
data = dict(np.load(cache)) if cache.exists() else {}

if not args.plot_only:
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    os.environ["JAX_PLATFORMS"] = "cuda"
    os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")  # the per-case executables outgrow a shared GPU under BFC
    sys.path.insert(0, str(ROOT))
    import jax
    import jax.numpy as jnp

    from scripts.benchmark_classical import classical_hat
    from scripts.benchmark_dno_fusion import build_variant
    from scripts.classical_optimized import HERO, hero_network, optimized_rollout, pad_trunk
    from solver.evals.eval_suite import FAMILY_CONFIGS
    from solver.evals.model_rollout import load_run
    from solver.solvers import time_integrator as ti
    from solver.solvers.dno_series_jax import _dno_series_hat

    def drift(eta: np.ndarray, xi: np.ndarray, depths: np.ndarray) -> np.ndarray:
        """(H(t) - H(0)) / H(0) with the exact operator, [frame, case]."""
        energy = []
        for case in range(depths.shape[0]):
            exact = ti.make_solver_params(1024, 2 * np.pi, jnp.asarray(depths[case:case + 1])[:, None], dno_order=6,
                                          pad_factor=8)
            eta_hat, xi_hat = jnp.fft.rfft(eta[:, case]), jnp.fft.rfft(xi[:, case])
            gxi = jnp.fft.irfft(_dno_series_hat(eta_hat, xi_hat, exact.k[:513], exact.g0[..., :513], nx=1024, order=6,
                                                pad_factor=8), n=1024)
            energy.append(np.asarray(0.5 * jnp.sum(xi[:, case] * gxi + eta[:, case] ** 2, axis=-1)))
        energy = np.stack(energy, axis=1)
        return energy / energy[:1] - 1

    heroes = {tag: pad_trunk(load_run(run, checkpoint="best_weight_ema", checkpoint_dir=directory))
              for tag, (run, directory) in SURROGATES.items()
              if any(f"{family}_{tag}_energy" not in data for family, _ in FAMILIES)}
    for family, _ in FAMILIES:
        with np.load(PANEL / f"reference_four_T200/{family}_trajs.npz") as saved:
            times, depths, truth, truth_xi = saved["times"], saved["depths"], saved["truth_eta"], saved["truth_xi"]
        initial = ti.State(eta=jnp.asarray(truth[0]), xi=jnp.asarray(truth_xi[0]))
        if f"{family}_reference_energy" not in data:
            data[f"{family}_reference_energy"] = drift(truth, truth_xi, depths)
        substeps = round(float(times[1] - times[0]) / 0.01)
        for method in METHODS:
            if f"{family}_{method}_energy" in data:
                continue
            eta, xi = [], []
            for case in range(depths.shape[0]):
                print(f"{family} {method}: case {case + 1}/{depths.shape[0]}", flush=True)
                depth = jnp.asarray(depths[case:case + 1])
                params = ti.make_solver_params(1024, 2 * np.pi, depth[:, None],
                                               dno_order=1 if method in heroes else method, pad_factor=1,
                                               filter_fraction=FAMILY_CONFIGS[family].filter_fraction)
                kernel = (dict(predict_hat=build_variant(heroes[method], jnp.log(depth), 1024, HERO, fft_ept=8,
                                                         solver_g0=params.g0[..., :513]),
                               network=hero_network(heroes[method], jnp.log(depth)), nnet=64) if method in heroes else
                          dict(predict_hat=partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024,
                                                   order=method, pad_factor=1, backend="interleaved_cufftdx",
                                                   precision="fp64")))
                state = ti.State(initial.eta[case:case + 1], initial.xi[case:case + 1])
                result = jax.jit(partial(optimized_rollout, params=params, substeps=substeps, **kernel))(
                    state, jnp.asarray(times))
                eta.append(np.asarray(result["eta"][:, 0]))
                xi.append(np.asarray(result["xi"][:, 0]))
            eta, xi = np.stack(eta, axis=1), np.stack(xi, axis=1)
            with np.errstate(invalid="ignore", over="ignore"):
                data[f"{family}_{method}"] = np.linalg.norm(eta - truth, axis=-1) / np.linalg.norm(truth, axis=-1)
                data[f"{family}_{method}_energy"] = drift(eta, xi, depths)
            data["times"] = times
            np.savez_compressed(cache, **data)

from style import AXIS, BLUE, INK, MUTED, TEXT_WIDTH, plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# The first frame is the initial condition, where every error and drift is zero.
times = data["times"][1:]
grays = LinearSegmentedColormap.from_list("orders", (AXIS, INK))(np.linspace(0, 1, 5))
for name, suffix, ylabel, reference in (
        ("error-vs-time", "", r"mean relative error of $\eta$ over 32 cases (%)", False),
        ("hamiltonian-drift", "_energy", r"mean of $|H(t) - H(0)| / H(0)$ over 32 cases (%)", True)):
    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.2), sharex=True)
    fig.subplots_adjust(left=0.08, right=0.985, top=0.89, bottom=0.1, hspace=0.3, wspace=0.2)
    for ax, (family, title) in zip(axes.flat, FAMILIES, strict=True):
        for order, color in zip(range(1, 6), grays, strict=True):
            ax.plot(times, 100 * np.abs(data[f"{family}_{order}{suffix}"][1:]).mean(axis=1), color=color, lw=1)
        if reference:
            ax.plot(times, 100 * np.abs(data[f"{family}_reference_energy"][1:]).mean(axis=1), color=MUTED, lw=1,
                    ls=(0, (3, 2)))
        ax.plot(times, 100 * np.abs(data[f"{family}_{PAPER}{suffix}"][1:]).mean(axis=1), color=BLUE, lw=1.6)
        ax.set_title(title, loc="left", pad=3)
        ax.set(xlim=(0, times[-1]), yscale="log")
    fig.supxlabel("$t$", fontsize=8.5, y=0.015)
    fig.supylabel(ylabel, fontsize=8.5, x=0.012)
    handles = [plt.Line2D([], [], color=BLUE, lw=1.6, label=r"learned surrogate $G_\theta$"),
               *(plt.Line2D([], [], color=color, lw=1, label=f"$M = {order}$")
                 for order, color in zip(range(1, 6), grays, strict=True))]
    if reference:
        handles.append(plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (3, 2)), label="reference"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), handlelength=1.5, columnspacing=1.2,
               bbox_to_anchor=(0.5, 0.995))
    for extension in ("pdf", "png"):
        fig.savefig(Path(__file__).resolve().parent / f"{name}.{extension}")
    for family, _ in FAMILIES:
        print(name, family, " ".join(f"{method}: {100 * np.abs(data[f'{family}_{method}{suffix}'][-1]).mean():.3g}%"
                                     for method in METHODS))
