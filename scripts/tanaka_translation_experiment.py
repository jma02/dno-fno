"""Advance isolated Tanaka waves with the order-1 series G0 + G1 and compare with the exact translated profile.

An isolated Tanaka wave is a traveling wave, so the exact solution at time t is the initial profile moved by c t,
with c the speed from Tanaka's method. Nothing is trained or tuned. The order-6 series is also advanced to show how
close the reference solver comes to the exact translation.

Run from the repository root: uv run --no-sync python -m scripts.tanaka_translation_experiment RUN_DIR --gpu 1.
Use --plot-only to redraw the figure from the saved arrays.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from scripts.analyze_rollout_translation_decomposition import compute_eta_alignment


def translate(profile: np.ndarray, displacement: np.ndarray, length: float) -> np.ndarray:
    """Band-limited periodic profiles moved to the right by displacement (one per row and column)."""
    k = 2 * np.pi * np.fft.rfftfreq(profile.shape[-1], d=length / profile.shape[-1])
    return np.fft.irfft(np.fft.rfft(profile) * np.exp(-1j * k * displacement[..., None]), n=profile.shape[-1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--per-group", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--figure", type=Path, default=Path("final-paper-plots/tanaka_translation"))
    args = parser.parse_args()
    archive_path = args.run_dir / "rollouts.npz"
    summary_path = args.run_dir / "summary.json"
    os.environ["JAX_PLATFORMS"] = "cpu" if args.plot_only else "cuda"
    if not args.plot_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS
        from solver.gen_data.tanaka_initial_conditions import TanakaPotentialRadicandError
        from solver.gen_data.tanaka_sampling import sample_tanaka_simulation
        from solver.gen_data.trajectory_family_adapters import construct_tanaka_trajectory_batch
        from solver.solvers import time_integrator as ti
        from solver.tanaka_ICs.modified_tanaka import make_default_tanaka_template, solve_modified_tanaka_batched

        numerics = PAPER_ROLLOUT_NUMERICS["tanaka"]
        nx, length, gravity = numerics.nx, numerics.length, numerics.gravity
        groups = ("main_m1_q0", "main_m1_q1", "steep_m1_q0", "steep_m1_q1")
        # Draws whose superposed potential is not real are skipped, as in dataset generation.
        samples, sample_groups, attempt = [], [], 0
        for group in groups:
            accepted = 0
            while accepted < args.per_group:
                sample = sample_tanaka_simulation(group, seed=args.seed, attempt_number=attempt)
                attempt += 1
                try:
                    construct_tanaka_trajectory_batch((sample,), numerics)
                except TanakaPotentialRadicandError:
                    continue
                samples.append(sample)
                sample_groups.append(group)
                accepted += 1
        initial = construct_tanaka_trajectory_batch(tuple(samples), numerics)
        depths = initial.depths
        template = make_default_tanaka_template(depth=1.0, gravity=gravity, direction=1, nx=nx, length=length,
                                                center=0.0, dno_order=numerics.integration_dno_order,
                                                pad_factor=numerics.pad_factor)
        alphas = np.array([sample.crests[0].alpha for sample in samples])
        directions = np.array([sample.crests[0].direction for sample in samples], dtype=np.float64)
        froude = np.asarray(solve_modified_tanaka_batched(template, jnp.asarray(alphas)).froude)
        speeds = directions * froude * np.sqrt(gravity * depths)

        times = np.linspace(0.0, 200.0, 251)
        state = ti.State(eta=jnp.asarray(initial.eta0), xi=jnp.asarray(initial.xi0))
        results = {}
        for order in (1, 6):
            print(f"order {order}: advancing {len(samples)} waves", flush=True)
            params = ti.make_solver_params(nx, length, jnp.asarray(depths)[:, None], gravity=gravity, dno_order=order,
                                           pad_factor=numerics.pad_factor, filter_fraction=0.25)
            result = ti.rollout(state, jnp.asarray(times), params, save_gxi=False, substeps_per_interval=80,
                                method="gl2_if", implicit_iterations=4, zero_mean_xi=True)
            results[order] = np.asarray(result["eta"])
        args.run_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archive_path, times=times, x=length * np.arange(nx) / nx, length=length, depths=depths,
                            alphas=alphas, directions=directions, speeds=speeds, groups=np.array(sample_groups),
                            eta0=initial.eta0, order1_eta=results[1], order6_eta=results[6])
        _write = {"seed": args.seed, "groups": list(groups), "per_group": args.per_group, "attempts": attempt,
                  "internal_dt": 0.01, "implicit_iterations": 4, "pad_factor": numerics.pad_factor, "band": 128}
        summary_path.write_text(json.dumps(_write, indent=2))

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final-paper-plots"))
    from style import BLUE, GRID, INK_2, ORANGE, TEXT_WIDTH, plt

    summary = json.loads(summary_path.read_text())
    with np.load(archive_path) as archive:
        data = dict(archive)
    times, x, length = data["times"], data["x"], float(data["length"])
    eta0, order1, order6 = data["eta0"], data["order1_eta"], data["order6_eta"]
    # The periodic xi has zero-mean slope, so building it removes the solitary wave's mean flow and leaves a uniform
    # current U. Over a flat bottom a uniform current moves the wave rigidly (Galilean invariance), so the exact
    # solution is eta0 moved by (c + U) t.
    k = 2 * np.pi * np.fft.rfftfreq(eta0.shape[-1], d=length / eta0.shape[-1])
    eta_x = np.fft.irfft(1j * k * np.fft.rfft(eta0), n=eta0.shape[-1])
    speed = data["speeds"]
    xi_x = data["directions"][:, None] * (np.abs(speed)[:, None]
                                          - np.sqrt((1 + eta_x**2) * (speed[:, None] ** 2 - 2 * eta0)))
    current = -xi_x.mean(axis=-1)
    exact = translate(eta0[None], (speed + current)[None] * times[:, None], length)
    _, displacement, _ = compute_eta_alignment(exact, order1, length)
    finite6 = np.all(np.isfinite(order6[-1]), axis=-1)

    def relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)

    aligned = translate(order1, -displacement, length)
    raw_series, aligned_series = relative(order1, exact), relative(aligned, exact)
    raw_error, aligned_error = raw_series[-1], aligned_series[-1]
    reference_error = relative(order6[-1, finite6], exact[-1, finite6])
    removed = 1 - aligned_error**2 / raw_error**2
    for key, values in (("order1_raw", raw_error), ("order1_aligned", aligned_error), ("order6", reference_error),
                        ("squared_error_removed", removed)):
        summary[f"terminal_{key}_median_percent"] = float(100 * np.median(values))
        summary[f"terminal_{key}_iqr_percent"] = (100 * np.quantile(values, [.25, .75])).tolist()
    summary["terminal_order6_max_percent"] = float(100 * reference_error.max())
    summary["removed_above_half"] = int(np.sum(removed > 0.5))
    summary["finite_order1"] = int(np.all(np.isfinite(order1), axis=(0, 2)).sum())
    summary["finite_order6"] = int(finite6.sum())
    summary["current_over_speed_percent"] = (100 * current / speed).tolist()
    summary["order1_speed_excess_percent"] = (100 * displacement[-1] / ((speed + current) * times[-1])).tolist()
    summary_path.write_text(json.dumps(summary, indent=2))
    print(json.dumps({key: value for key, value in summary.items() if "median" in key or key in (
        "removed_above_half", "finite_order1", "finite_order6", "terminal_order6_max_percent")}, indent=2))
    print("order-1 speed excess %:", np.round(summary["order1_speed_excess_percent"], 3))

    representative = int(np.argmin(np.abs(raw_error - np.median(raw_error))))
    ref, approx, moved = exact[-1, representative], order1[-1, representative], aligned[-1, representative]
    shift = float(displacement[-1, representative])
    fig, (crest, errors) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.1), width_ratios=(1.25, 1))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.86, wspace=0.3)
    # Distance from the exact crest, wrapped onto the periodic domain.
    offset = np.mod(x - x[np.argmax(ref)] + length / 2, length) - length / 2
    order = np.argsort(offset)
    crest.axhline(0, color=GRID, lw=0.6, zorder=0)
    crest.plot(offset[order], ref[order], color=INK_2, label="exact")
    crest.plot(offset[order], approx[order], color=BLUE, label=r"$G_0 + G_1$")
    crest.plot(offset[order], moved[order], color=ORANGE, ls=(0, (1.2, 1.6)), lw=1.3,
               label=r"$G_0 + G_1$ moved back by $\delta$")
    crest.set(xlim=(-1.5, 1.5), ylim=(-0.06 * ref.max(), 1.35 * ref.max()),
              xlabel=r"distance from the exact crest")
    crest.set_ylabel(r"$\eta$", labelpad=2)
    crest.set_title(rf"Crest at $t = {times[-1]:g}$, shift $\delta = {abs(shift):.3f}$", loc="left", pad=3)
    crest.legend(loc="upper left", handlelength=1.8, ncol=3, fontsize=6.5, columnspacing=1.0)
    for series, color, label in ((raw_series, BLUE, "unaligned"), (aligned_series, ORANGE, "aligned")):
        quartiles = 100 * np.quantile(series, [.25, .5, .75], axis=-1)
        errors.fill_between(times, quartiles[0], quartiles[2], color=color, alpha=0.18, lw=0)
        errors.plot(times, quartiles[1], color=color, label=label)
    errors.set(xlabel=r"$t$", xlim=(0, times[-1]), ylim=(0, None))
    errors.set_title(r"Relative error of $\eta$ (%)", loc="left", pad=3)
    errors.legend(loc="upper left", handlelength=1.8)
    for extension in ("pdf", "png"):
        fig.savefig(args.figure.with_suffix(f".{extension}"))
    plt.close(fig)
