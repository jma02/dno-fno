"""Translation and shape errors for isolated Tanaka waves."""

import jax
import jax.numpy as jnp
import numpy as np

from scripts.analyze_rollout_translation_decomposition import aligned_fields, optimal_displacement
from solver.solvers.time_integrator import State, make_solver_params, rollout
from style import BLUE, INK, ROOT, TEAL, WIDTH, panel_title, plt, save


def translations() -> None:
    # The archived prediction is a surrogate. Recompute the first-order rollout.
    length = 2 * np.pi
    with np.load(ROOT / "paper-plots/plot-data.npz") as data, jax.enable_x64(True):
        times = data["rollout_tanaka_times"]
        reference = data["rollout_tanaka_truth_eta"]
        nx = reference.shape[-1]
        initial = State(jnp.asarray(reference[0]), jnp.asarray(data["rollout_tanaka_truth_xi"][0]))
        params = make_solver_params(nx, length, float(data["rollout_tanaka_depth"]),
                                    dno_order=1, pad_factor=8, filter_fraction=2 * 128 / nx)
        steps = round((times[1] - times[0]) / 0.01)
        prediction = np.asarray(jax.jit(lambda state: rollout(
            state, jnp.asarray(times), params, save_gxi=False, substeps_per_interval=steps,
            method="gl2_if", implicit_iterations=4, zero_mean_xi=True,
        )["eta"])(initial))
    if not np.isfinite(prediction).all():
        raise FloatingPointError("The first-order Tanaka rollout produced a non-finite elevation.")
    shifts = np.array([optimal_displacement(p, r, length) for p, r in zip(prediction, reference, strict=True)])
    aligned = aligned_fields(prediction, shifts, length)
    norm = np.linalg.norm(reference, axis=-1)

    fig, (profiles, errors) = plt.subplots(1, 2, figsize=(WIDTH, 5.1))
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.19, top=0.755, wspace=0.31)
    panel_title(profiles, "a", rf"Tanaka crest at $t = {times[-1]:g}$")
    panel_title(errors, "b", "Elevation error over time")
    distance = (np.arange(nx) - nx // 2) * length / nx
    center = nx // 2 - reference[-1].argmax()
    profiles.plot(distance, np.roll(reference[-1], center), color=INK, label="M6 reference")
    for field, label, color, ls in (
        (prediction, r"$G_0 + G_1$ before alignment", BLUE, "-"),
        (aligned, r"$G_0 + G_1$ after alignment", TEAL, "--"),
    ):
        profiles.plot(distance, np.roll(field[-1], center), color=color, ls=ls, label=label)
        values = np.linalg.norm(field - reference, axis=-1) / norm
        errors.plot(times, values, color=color, ls=ls)
        errors.annotate(f"{values[-1]:.3f}", (times[-1], values[-1]), xytext=(-3, 6),
                        textcoords="offset points", ha="right", color=color, weight="bold")
    profiles.set(xlim=(-0.45, 0.45), xticks=(-0.4, -0.2, 0, 0.2, 0.4), xlabel=r"Position $x-x_{\rm ref}$",
                 ylabel=r"Elevation $\eta$", ylim=(-0.001, 0.025), yticks=(0, 0.01, 0.02))
    profiles.annotate("", xy=(0, 0.020), xytext=(shifts[-1], 0.020),
                      arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 2, "shrinkA": 0, "shrinkB": 0})
    profiles.annotate(f"{abs(shifts[-1]):.3f}", xy=(shifts[-1] / 2, 0.020), xytext=(0, 6),
                      textcoords="offset points", ha="center", color=TEAL, weight="bold")
    errors.set(xlabel="Time $t$", ylabel=r"Relative $L^2$ error", xlim=(0, times[-1]), xticks=(0, 50, 100, 150, 200),
               ylim=(0, 0.85), yticks=(0, 0.25, 0.5, 0.75))
    fig.legend(loc="upper center", ncols=3)
    save(fig, "tanaka_translation")
