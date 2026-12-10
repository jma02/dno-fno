"""Plot the single-crest Tanaka translation comparison from plot-data.npz.

Run from the repository with uv run python paper-plots/plot_tanaka_translation.py.
"""

from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from paper_figure_style import BLUE, INK, ORANGE, set_paper_style

PLOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PLOT_DIR.parent))
from scripts.analyze_rollout_translation_decomposition import aligned_fields, optimal_displacement  # noqa: E402
from solver.solvers.time_integrator import State, make_solver_params, rollout  # noqa: E402

LENGTH = 2 * np.pi
BAND = 128


if __name__ == "__main__":
    jax.config.update("jax_enable_x64", True)
    with np.load(PLOT_DIR / "plot-data.npz") as archive:
        reference = archive["rollout_tanaka_truth_eta"]
        initial = State(jnp.asarray(reference[0]), jnp.asarray(archive["rollout_tanaka_truth_xi"][0]))
        times = archive["rollout_tanaka_times"]
        depth = float(archive["rollout_tanaka_depth"])
        case_id = int(archive["rollout_tanaka_case_id"])

    nx = reference.shape[-1]
    params = make_solver_params(nx, LENGTH, depth, dno_order=1, pad_factor=8, filter_fraction=2 * BAND / nx)
    steps = round((times[1] - times[0]) / 0.01)
    prediction = np.asarray(jax.jit(lambda state: rollout(
        state, jnp.asarray(times), params, save_gxi=False, substeps_per_interval=steps,
        method="gl2_if", implicit_iterations=4, zero_mean_xi=True,
    )["eta"])(initial))
    if not np.isfinite(prediction).all():
        raise FloatingPointError("The first-order Tanaka rollout produced a non-finite elevation.")

    shifts = np.array([optimal_displacement(p, r, LENGTH) for p, r in zip(prediction, reference, strict=True)])
    aligned = aligned_fields(prediction, shifts, LENGTH)
    norm = np.linalg.norm(reference, axis=-1)
    raw_error = np.linalg.norm(prediction - reference, axis=-1) / norm
    aligned_error = np.linalg.norm(aligned - reference, axis=-1) / norm
    print(f"Tanaka case {case_id}, h = {depth:.5f}, a/h = {reference[0].max() / depth:.3f}. "
          f"At t = {times[-1]:g}: displacement {shifts[-1]:+.5f}, "
          f"relative error before alignment {raw_error[-1]:.3f}, after alignment {aligned_error[-1]:.3f}.")

    set_paper_style()
    fig, (profiles, errors) = plt.subplots(2, 1, figsize=(6.5, 3.15))
    fig.subplots_adjust(left=0.12, right=0.73, bottom=0.15, top=0.97, hspace=0.68)

    # Center the periodic coordinates on the final reference crest.
    crest = int(reference[-1].argmax())
    distance = (np.arange(nx) - nx // 2) * LENGTH / nx
    for surface, label, color, style in (
        (reference[-1], "Reference ($M=6$)", INK, "-"),
        (prediction[-1], "$G_0+G_1$", BLUE, "-"),
        (aligned[-1], "$G_0+G_1$, aligned", ORANGE, "--"),
    ):
        profiles.plot(distance, np.roll(surface, nx // 2 - crest), label=label, color=color, ls=style)
    profiles.set(xlim=(-0.45, 0.45), xticks=(-0.4, -0.2, 0, 0.2, 0.4), xlabel=r"Position $x-x_{\rm ref}$ at $t=200$",
                 ylabel=r"Elevation $\eta$", ylim=(-0.001, 0.025), yticks=(0, 0.01, 0.02))
    arrow_y = 0.020
    profiles.annotate("", xy=(0, arrow_y), xytext=(shifts[-1], arrow_y),
                      arrowprops={"arrowstyle": "->", "color": ORANGE, "lw": 0.9, "shrinkA": 0, "shrinkB": 0})
    profiles.annotate(f"{abs(shifts[-1]):.3f}", xy=(shifts[-1] / 2, arrow_y),
                      xytext=(0, 2), textcoords="offset points", ha="center", color=ORANGE, fontsize=8)

    for values, label, color, style in (
        (raw_error, "Before alignment", BLUE, "-"),
        (aligned_error, "After alignment", ORANGE, "--"),
    ):
        errors.plot(times, values, color=color, ls=style, label=label)
        errors.annotate(f"{values[-1]:.3f}", (times[-1], values[-1]), xytext=(-4, 4),
                        textcoords="offset points", ha="right", color=color, fontsize=8)
    errors.set(xlabel="Time $t$", ylabel=r"Relative $L^2$ error", xlim=(0, times[-1]), xticks=(0, 50, 100, 150, 200),
               ylim=(0, 0.85), yticks=(0, 0.25, 0.5, 0.75))
    for ax, panel in ((profiles, "(a)"), (errors, "(b)")):
        ax.text(-0.17, 1.0, panel, transform=ax.transAxes, va="top")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5))

    output = PLOT_DIR / "figures" / "tanaka_translation"
    output.parent.mkdir(exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output.with_suffix(f".{extension}"), dpi=180)
