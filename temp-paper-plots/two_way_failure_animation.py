"""Animation of one slope-law JONSWAP/TMA panel case: the slope-law retrain against Craig-Sulem M2 and M3.

Default: case 16, a two-way sea at finite depth (h = 0.20, gamma 5, k_p h = 0.79), where the epoch-16 retrain's final
surface error is 59x M3's and 5x M2's.

Stage 1 (GPU, cached in outputs/jonswap_slope_panel_20261114/diagnosis/animation_case<C>_epoch<E>.npz) reruns the case
with frames every 0.4 (internal step 0.01, as the panel): the truth with the reference protocol (Craig-Sulem M6, pad 8,
FP64 GL2) and the retrain's weight EMA, M2 and M3 on the lagged optimized kernel. It checks the truth against the
panel reference and the final errors against the panel's. Stage 2 draws the surface, the surface error and the error
over time, written as MP4 (ffmpeg from imageio-ffmpeg) and GIF to temp-paper-plots. The error over time is measured in
the linear wave-energy norm sqrt(sum |eta^|^2 + (omega/g)^2 |xi^|^2): in a two-way sea the surface norm alone swings by
a factor of three as the opposing wave trains pass through each other, and the relative surface error with it.

    CUDA_VISIBLE_DEVICES=1 uv run --no-sync --with imageio-ffmpeg temp-paper-plots/two_way_failure_animation.py [--case 16]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "outputs/jonswap_slope_panel_20261114"
RUN = ROOT / "outputs/c27_nested_b16_jonswap_slope_20261114"
TRUTH, RETRAINED, M2, M3 = "#222831", "#7a3fb0", "#c45b22", "#178a60"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--case", type=int, default=16)
parser.add_argument("--epoch", type=int, default=16)
args = parser.parse_args()
cache = PANEL / f"diagnosis/animation_case{args.case}_epoch{args.epoch}.npz"
times = np.linspace(0.0, 200.0, 501)
groups = json.loads((PANEL / "reference_T200/jonswap_tma_summary.json").read_text())["evaluation_source"]["selected_parameter_group_ids"]
with np.load(PANEL / "reference_T200/jonswap_tma_trajs.npz") as saved:
    depth = float(saved["depths"][args.case])
    reference_eta = saved["truth_eta"][:, args.case]
    initial_eta, initial_xi = saved["truth_eta"][0, args.case:args.case + 1], saved["truth_xi"][0, args.case:args.case + 1]
classical = json.loads((PANEL / "classical_T200_lag/jonswap_tma.json").read_text())["orders"]
panel_errors = {"M2": classical["2"]["terminal_eta_errors"][args.case], "M3": classical["3"]["terminal_eta_errors"][args.case],
                "retrain": json.loads((PANEL / f"retrain_epoch{args.epoch}/jonswap_tma.json").read_text())
                ["orders"]["hero"]["terminal_eta_errors"][args.case]}

if not cache.exists():
    os.environ.setdefault("JAX_PLATFORMS", "cuda")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    sys.path.insert(0, str(ROOT))
    import jax
    import jax.numpy as jnp

    from scripts.benchmark_classical import classical_hat
    from scripts.benchmark_dno_fusion import build_variant
    from scripts.classical_optimized import HERO, hero_network, optimized_rollout
    from solver.evals.eval_suite import FAMILY_CONFIGS
    from solver.evals.model_rollout import load_run
    from solver.solvers import time_integrator as ti

    jax.config.update("jax_enable_x64", True)
    saved_times, substeps = jnp.asarray(times), round(float(times[1] - times[0]) / 0.01)
    initial = ti.State(jnp.asarray(initial_eta), jnp.asarray(initial_xi))
    depths = jnp.asarray([depth])
    filter_fraction = FAMILY_CONFIGS["jonswap_tma"].filter_fraction
    params = ti.make_solver_params(1024, 2 * np.pi, depths[:, None], dno_order=6, pad_factor=8, filter_fraction=filter_fraction)
    truth = jax.jit(lambda state: ti.rollout(state, saved_times, params, save_gxi=False, substeps_per_interval=substeps,
                                             method="gl2_if", implicit_iterations=4, zero_mean_xi=True))(initial)
    fields = {"truth_eta": np.asarray(truth["eta"])[:, 0], "truth_xi": np.asarray(truth["xi"])[:, 0]}
    hero = load_run(RUN, checkpoint="best_weight_ema", checkpoint_dir=PANEL / f"retrain_ckpts/epoch{args.epoch}")
    for name in ("retrain", "M2", "M3"):
        params = ti.make_solver_params(1024, 2 * np.pi, depths[:, None], dno_order=1 if name == "retrain" else int(name[1]),
                                       pad_factor=1, filter_fraction=filter_fraction)
        kernel = (dict(predict_hat=build_variant(hero, jnp.log(depths), 1024, HERO, fft_ept=8, solver_g0=params.g0[..., :513]),
                       network=hero_network(hero, jnp.log(depths)), nnet=64) if name == "retrain" else
                  dict(predict_hat=partial(classical_hat, k=params.k[:513], g0=params.g0[..., :513], nx=1024, order=int(name[1]),
                                           pad_factor=1, backend="interleaved_cufftdx", precision="fp64")))
        rollout = jax.jit(partial(optimized_rollout, params=params, substeps=substeps, **kernel))(initial, saved_times)
        fields |= {f"{name}_eta": np.asarray(rollout["eta"])[:, 0], f"{name}_xi": np.asarray(rollout["xi"])[:, 0]}
    np.savez(cache, times=times, **fields)

fields = dict(np.load(cache))
truth = fields["truth_eta"]
surfaces = {name: fields[f"{name}_eta"] for name in ("retrain", "M2", "M3")}
nx = truth.shape[-1]
k = np.arange(nx // 2 + 1)
weight = np.concatenate(([0.0], np.full(k.size - 1, 2.0)))  # both signs of each nonzero mode
omega = np.sqrt(k * np.tanh(k * depth))  # gravity 1


def energy_norm(eta: np.ndarray, xi: np.ndarray) -> np.ndarray:
    return np.sqrt(np.sum(weight * (np.abs(np.fft.rfft(eta, axis=-1)) ** 2 + omega ** 2 * np.abs(np.fft.rfft(xi, axis=-1)) ** 2), axis=-1))


relative = {name: 100 * energy_norm(surfaces[name] - truth, fields[f"{name}_xi"] - fields["truth_xi"])
            / energy_norm(truth, fields["truth_xi"]) for name in surfaces}
final = {name: 100 * np.linalg.norm(surfaces[name][-1] - truth[-1]) / np.linalg.norm(truth[-1]) for name in surfaces}
print(f"truth vs panel reference at shared frames: max relative {np.max(np.linalg.norm(truth[::2] - reference_eta, axis=-1) / np.linalg.norm(reference_eta, axis=-1)):.1e}")
print("final surface error, this run vs panel: " + ", ".join(f"{name} {final[name]:.4f}% vs {100 * panel_errors[name]:.4f}%" for name in final))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter  # noqa: E402

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2", "xtick.color": "#59616a", "ytick.color": "#59616a",
})
regime, gamma, _ = groups[args.case].split("__")
x = 2 * np.pi * np.arange(nx) / nx
kp = int(k[np.argmax(np.abs(np.fft.rfft(truth[0])) ** 2)])
surface_limit = 1.15 * np.abs(truth).max()
power = int(np.floor(np.log10(np.abs(surfaces["retrain"] - truth).max())))
errors = {name: (surfaces[name] - truth) / 10.0 ** power for name in surfaces}
error_limit = 1.15 * np.abs(errors["retrain"]).max()
styles = {"retrain": dict(color=RETRAINED, lw=1.4, ls="-", label=f"Retrain, epoch {args.epoch}"),
          "M2": dict(color=M2, lw=1.3, ls="--", label="Craig–Sulem M2"),
          "M3": dict(color=M3, lw=1.3, ls="-.", label="Craig–Sulem M3")}

fig = plt.figure(figsize=(12, 9))
grid = fig.add_gridspec(3, 1, height_ratios=(1, 1, 0.95), hspace=0.42, left=0.08, right=0.84, top=0.85, bottom=0.07)
ax_surface, ax_error, ax_growth = (fig.add_subplot(grid[i]) for i in range(3))
fig.suptitle(f"Two-way sea, {regime} depth: the retrain against Craig–Sulem, T = 200", x=0.08, y=0.975, ha="left", fontsize=18)
fig.text(0.08, 0.915, f"Slope-law JONSWAP/TMA test case {args.case} · h = {depth:.2f}, $k_p h$ = {kp * depth:.2f}, "
         f"γ = {gamma.removeprefix('gamma_').replace('p', '.')}, equal energy in both directions · lagged kernel, FP64 truth (M6, pad 8)",
         color="#59616a", fontsize=10.5)
fig.text(0.08, 0.885, f"Final relative surface error (panel metric): retrain {final['retrain']:.2g}%  ·  M2 {final['M2']:.2g}%  ·  "
         f"M3 {final['M3']:.2g}%", color="#222831", fontsize=11)
truth_line, = ax_surface.plot(x, truth[0], color=TRUTH, lw=1.8, label="Truth")
model_line, = ax_surface.plot(x, surfaces["retrain"][0], color=RETRAINED, lw=1.1, label=styles["retrain"]["label"])
ax_surface.set(xlim=(0, 2 * np.pi), ylim=(-surface_limit, surface_limit), ylabel="η")
ax_surface.set_title("Surface elevation", loc="left", fontsize=12)
ax_surface.set_title("the retrain lies on top of the truth at this scale", loc="right", fontsize=10, color="#777f86")
ax_surface.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=10)
clock = ax_surface.text(0.995, 0.93, "", transform=ax_surface.transAxes, ha="right", fontsize=11, color="#222831")
error_lines = {name: ax_error.plot(x, errors[name][0], **{**style, "lw": style["lw"] - 0.2})[0] for name, style in styles.items()}
ax_error.axhline(0, color="#c6cbd0", lw=0.8, zorder=0)
ax_error.set(xlim=(0, 2 * np.pi), ylim=(-error_limit, error_limit), ylabel=rf"$\eta - \eta_{{\rm true}}$  ($\times 10^{{{power}}}$)")
ax_error.set_title("Surface error", loc="left", fontsize=12)
ax_error.set_title(f"vertical scale {surface_limit / (error_limit * 10.0 ** power):.0f}× finer than above", loc="right",
                   fontsize=10, color="#777f86")
ax_error.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=10)
ax_error.set_xlabel("x", labelpad=2)
growth_lines = {name: ax_growth.plot([], [], **style)[0] for name, style in styles.items()}
growth_dots = {name: ax_growth.plot([], [], "o", color=style["color"], ms=5)[0] for name, style in styles.items()}
readouts = {name: ax_growth.text(1.05, 0.8 - 0.17 * i, "", transform=ax_growth.transAxes, fontsize=10.5, color="#222831")
            for i, name in enumerate(styles)}
for i, (name, style) in enumerate(styles.items()):
    ax_growth.plot([1.015, 1.04], [0.83 - 0.17 * i] * 2, transform=ax_growth.transAxes, clip_on=False,
                   color=style["color"], ls=style["ls"], lw=style["lw"])
ax_growth.set(xlim=(0, 200), ylim=(0, 1.1 * relative["retrain"].max()), xlabel="t", ylabel="relative error (%)")
ax_growth.set_title("Error over time, in the wave-energy norm (η and ξ)", loc="left", fontsize=12)
ax_growth.grid(axis="y", lw=0.6)
hold = 45


def draw(frame: int) -> None:
    i = min(frame, len(times) - 1)
    truth_line.set_ydata(truth[i])
    model_line.set_ydata(surfaces["retrain"][i])
    clock.set_text(f"t = {times[i]:5.1f}")
    for name in styles:
        error_lines[name].set_ydata(errors[name][i])
        growth_lines[name].set_data(times[:i + 1], relative[name][:i + 1])
        growth_dots[name].set_data([times[i]], [relative[name][i]])
        readouts[name].set_text(f"{'Retrain' if name == 'retrain' else name}  {relative[name][i]:.3g}%")


for path, writer, frames, dpi in (
        (ROOT / f"temp-paper-plots/two-way-failure-case{args.case}.mp4",
         FFMpegWriter(fps=30, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "20"]), range(len(times) + hold), 120),
        (ROOT / f"temp-paper-plots/two-way-failure-case{args.case}.gif", PillowWriter(fps=15),
         [*range(0, len(times), 2), *[len(times) - 1] * (hold // 2)], 70)):
    if path.suffix == ".mp4":
        try:
            import imageio_ffmpeg

            plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            print("imageio-ffmpeg not available (run with --with imageio-ffmpeg); skipping MP4")
            continue
    FuncAnimation(fig, draw, frames=frames).save(path, writer=writer, dpi=dpi, savefig_kwargs={"facecolor": "white"})
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size / 1e6:.1f} MB)")
plt.close(fig)
