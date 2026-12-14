"""Translation and shape errors for isolated Tanaka waves."""

import jax
import jax.numpy as jnp
import numpy as np

from scripts.analyze_rollout_translation_decomposition import aligned_fields, optimal_displacement
from solver.solvers.time_integrator import State, make_solver_params, rollout
from style import BLUE, INK, LIGHT, ROOT, TEAL, WIDTH, panel_title, plt, save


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


def mlp_translation() -> None:
    with np.load(ROOT / "outputs/mlp_tanaka_tangent_20261118/tangent_experiment/rollouts.npz") as data:
        x, length = data["x"], float(data["length"])
        completed = np.flatnonzero(data["completed"])
        raw = data["raw_relative_error"][-1, completed]
        case = completed[np.argmin(np.abs(raw - np.median(raw)))]
        ref, predicted = data["truth_eta"][-1, case], data["pred_eta"][-1, case]
        shift = float(data["shift"][-1, case])
        depth, time = data["depths"][case], data["times"][-1]
    moved = np.interp(x, x - shift, predicted, period=length)
    peak = x[ref.argmax()]
    window = (peak - 0.42, peak + 0.42)
    top = 1.06 * max(ref.max(), predicted.max())

    fig, (whole, crest) = plt.subplots(1, 2, figsize=(WIDTH, 5.1), width_ratios=(1.4, 1))
    fig.subplots_adjust(left=0.09, right=0.975, bottom=0.19, top=0.755, wspace=0.25)
    panel_title(whole, "a", rf"Isolated Tanaka wave at $t = {time:g}$")
    panel_title(crest, "b", rf"Crest shift $s = {abs(shift):.3f}$")
    whole.text(0.96, 0.89, rf"$h = {depth:.3g}$", transform=whole.transAxes, ha="right")
    whole.axhline(0, color=LIGHT, lw=1, zorder=0)
    whole.axvspan(*window, color=LIGHT, alpha=0.4, lw=0, zorder=0)
    whole.set_xticks(np.linspace(0, length, 5), ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
    whole.set(xlim=(0, length), ylim=(-0.06 * top, 1.12 * top), ylabel=r"Elevation $\eta$", xlabel="Position $x$")
    for field, label, color in ((ref, "M6 reference", INK), (predicted, "MLP rollout", BLUE)):
        whole.plot(x, field, color=color)
        crest.plot(x, field, color=color, label=label)
        crest.vlines(x[field.argmax()], 0, field.max(), color=color, lw=1.4, ls=":")
    crest.plot(x, moved, color=TEAL, ls="--", label="MLP moved back by $s$")
    crest.set(xlim=window, ylim=(0.25 * top, 1.04 * top), yticks=(0.025, 0.05, 0.075), xlabel="Position $x$")
    fig.legend(loc="upper center", ncols=3)
    save(fig, "../temp-paper-plots/chenliu/mlp_tangent_experiment")
