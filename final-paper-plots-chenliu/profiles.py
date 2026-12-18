"""Wave examples and the near-median and severe cases for the epoch-10 EMA."""

from collections.abc import Iterator
from string import ascii_lowercase

import numpy as np
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MaxNLocator

from mode_balance import RC
from scripts.held_out_figures import TAG, TEST_PANEL, median_case, profile_snapshots
from style import (
    BLUE, FAMILIES, GRAY, INK, LIGHT, OUT, PANEL, RED, SKY, WIDTH, panel_title, plt, save, scientific,
)

# Row in the reference archive and saved times.
SEVERE = {
    "stokes": (23, (0, 40, 80, 127.2, 160, 200)),
    "tanaka": (3, (0, 0.8, 1.11, 1.6, 3.2, 200)),
    "benjamin_feir": (0, (0, 40, 80, 120, 153.58, 200)),
    "jonswap_tma": (27, (0, 40, 80, 101.6, 160, 200)),
}
PERIOD = 2 * np.pi
DASH = (0, (3.0, 2.2))


def domain(ax: Axes) -> None:
    ax.set(xlim=(0, PERIOD), xlabel="Position $x$")
    ax.set_xticks(np.linspace(0, PERIOD, 5), ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])


def examples() -> None:
    with np.load(OUT / "profiles/wave-profile-examples-data.npz") as data:
        x, profiles, depth, time = data["x"], data["eta"], data["depth"], data["time"]
    panels = (("Stokes", "deep water"), ("Stokes", "finite depth"),
              ("Tanaka", "single crest"), ("Tanaka", "three crests"),
              ("Benjamin–Feir", "initial"), ("Benjamin–Feir", "modulated"),
              ("JONSWAP/TMA", "finite depth"), ("JONSWAP/TMA", "deep water"))
    fig, axes = plt.subplots(4, 2, figsize=(WIDTH, 10.7), sharex=True)
    fig.subplots_adjust(left=0.092, right=0.982, top=0.946, bottom=0.084, hspace=0.59, wspace=0.206)
    for ax, letter, (family, description), profile, h, t in zip(
        axes.flat, ascii_lowercase[:8], panels, profiles, depth, time, strict=True
    ):
        details = [f"$h={h:.3g}$"]
        if family == "Stokes":
            details.insert(0, f"$k={1 + np.argmax(abs(np.fft.rfft(profile))[1:])}$")
        if description == "single crest":
            details.append(f"$a/h={profile.max() / h:.2f}$")
        if family in ("Benjamin–Feir", "JONSWAP/TMA"):
            details.append(f"$t={t:.3g}$")
        panel_title(ax, letter, f"{family}, {description}", size=16)
        ax.text(1, 1.075, "   ".join(details), transform=ax.transAxes, ha="right", va="bottom", color=GRAY, fontsize=14)
        ax.axhline(0, color=LIGHT, lw=1.2, zorder=0)
        ax.plot(x, profile, color=BLUE)
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]))
        ax.margins(y=0.13)
    # Keep the scale fixed as the Benjamin–Feir modulation grows.
    limits = [ax.get_ylim() for ax in axes[2]]
    for ax in axes[2]:
        ax.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
    # Shade the water below each surface, down to the bottom of its panel.
    for ax, profile in zip(axes.flat, profiles, strict=True):
        bottom, top = ax.get_ylim()
        ax.fill_between(x, profile, bottom, color=SKY, alpha=0.16, lw=0)
        ax.set_ylim(bottom, top)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\eta$")
    for ax in axes[-1]:
        domain(ax)
    save(fig, "profiles/wave-profile-examples")


def interpolate(profile: np.ndarray, points: np.ndarray) -> np.ndarray:
    coefficients = np.fft.rfft(profile) / profile.size
    coefficients[1:-1] *= 2
    return np.real(np.exp(1j * np.outer(points, np.arange(coefficients.size))) @ coefficients)


def zoom(ax: Axes, x: np.ndarray, ref: np.ndarray, prediction: np.ndarray, *, compact: bool = False) -> None:
    # Refine the worst grid location within one cell, then narrow the window until the gap is visible.
    j = int(np.argmax(abs(prediction - ref)))
    fine = x[j] + np.linspace(-1, 1, 401) * x[1]
    gap = abs(interpolate(prediction, fine) - interpolate(ref, fine))
    centre, worst = fine[gap.argmax()], float(gap.max())
    width = 8 * x[1]
    while True:
        window = centre + np.linspace(-0.5, 0.5, 200) * width
        a = interpolate(ref, window)
        if np.ptp(a) <= 3 * worst:
            break
        width /= 2
    b = interpolate(prediction, window)
    if compact:
        on_left = centre % PERIOD < PERIOD / 2
        inset = ax.inset_axes((.025 if on_left else .555, 1.08, .42, .37))
        ax.text(.72 if on_left else .28, 1.26, rf"$\Delta={scientific(worst)}$", ha="center",
                va="center", color=GRAY, fontsize=7.4, transform=ax.transAxes)
    else:
        left = float(np.clip(centre / PERIOD - 0.16, 0.027, 0.653))
        inset = ax.inset_axes((left, 0.63, 0.32, 0.228))
        inset.text(0.5, 1.07, rf"Max. gap  ${scientific(worst)}$", ha="center", va="bottom",
                   color=GRAY, fontsize=13, transform=inset.transAxes)
    scale = .45 if compact else 1.
    inset.plot(window, a, color=INK, lw=2.5 * scale)
    inset.plot(window, b, color=SKY, ls=DASH, lw=2.5 * scale)
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    inset.set(xlim=(window[0], window[-1]), ylim=(lo - 0.23 * (hi - lo), hi + 0.23 * (hi - lo)),
              xticks=[], yticks=[])
    for spine in inset.spines.values():
        spine.set(visible=True, color="#767676", linewidth=1.1 * scale)
    point = (centre % PERIOD, interpolate(ref, np.array([centre]))[0])
    ax.add_artist(ConnectionPatch(point, (0.5, 0), ax.transData, inset.transAxes,
                                  color="#767676", lw=1.3 * scale, shrinkA=5 * scale, zorder=1, clip_on=not compact))
    ax.plot(*point, "o", ms=11 * scale, mfc="none", mec=RED, mew=1.65 * scale, zorder=5, clip_on=False)


def snapshot_data(severe: bool) -> Iterator[tuple[str, str, float, np.ndarray, np.ndarray, np.ndarray]]:
    """Load each reference and surrogate at the same six times, including off-grid events."""
    suffix = "-severe" if severe else ""
    panel = PANEL if severe else TEST_PANEL
    surrogate = dict(np.load(panel / TAG / f"profile_snapshots{suffix}.npz"))
    for family, title in FAMILIES:
        case, times = SEVERE[family]
        archive = panel / f"{family}_trajs.npz"
        if not severe:
            case = median_case(family)
            times = (0, 40, 80, 120, 160, 200)
            title = f"{title}  ·  Near-median test case"
        elif family == "benjamin_feir":
            archive = PANEL / "bf_profile_3711768.npz"
        with np.load(archive) as saved:
            saved_times = saved["times"]
            frames = [int(np.argmin(abs(saved_times - t))) for t in times]
            depth = saved["depths"][case]
            reference = saved["truth_eta"][frames, case]
        model = surrogate[family][frames]
        # The peak collision and peak envelope were saved between the regular output frames.
        for i, (t, frame) in enumerate(zip(times, frames, strict=True)):
            if round(100 * saved_times[frame]) != round(100 * t):
                reference[i], model[i] = surrogate[f"{family}_{round(100 * t)}"]
        yield family, title, depth, np.asarray(times), reference, model


def snapshots(severe: bool) -> None:
    if not severe:
        for family, title, depth, times, reference, model in snapshot_data(False):
            draw_snapshots(f"profiles/profile-snapshots-{family.replace('_', '-')}", title,
                           f"$h={depth:.3g}$", times, reference, model)
        return

    with plt.rc_context(RC):
        overview, panels = plt.subplots(4, 3, figsize=(6.5, 4.85))
        overview.subplots_adjust(left=.10, right=.982, bottom=.094, top=.804, hspace=.68, wspace=.105)
        profile_labels(overview, envelope=True)
        for ax, label in zip(panels[0], ("Initial state, $t=0$", "Selected event", "Final state, $t=200$"), strict=True):
            ax.text(.5, 1.56, label, transform=ax.transAxes, ha="center", va="bottom", fontsize=9.1, weight="bold")
        for row, data in enumerate(snapshot_data(True)):
            compact_profiles(row, panels[row], *data)
        save(overview, "profiles/four-families")


def held_out_snapshots() -> None:
    for family in ("focused", "hump"):
        for group, (case, times, ref, model) in profile_snapshots(family).items():
            parameters = rf"$h={case['depth']:.3g}$"
            note = ""
            if family == "focused":
                regime = "Finite depth" if group == "finite" else "Deep water"
                title = f"Focused wave group {case['case_id']}  ·  {regime}"
                parameters += rf"    $k_p={case['peak_wavenumber']:.3g}$    $k_p A={case['peak_wavenumber'] * case['amplitude']:.2f}$"
                note = case["crest_note"]
            else:
                title = "Gaussian hump released from rest  ·  Shallow water"
                parameters += rf"    $\sigma={case['width']:.3g}$    $A={case['amplitude']:.3g}$"
            draw_snapshots(f"profiles/{family}-profiles-{group}", title, parameters, times, ref, model,
                           crest_time=case.get("crest_t"), note=note)


def draw_snapshots(stem: str, title: str, parameters: str, times: np.ndarray, reference: np.ndarray,
                   model: np.ndarray, *, crest_time: float | None = None,
                   note: str = "") -> None:
    nx = reference.shape[-1]
    x = PERIOD * np.arange(nx) / nx
    low, high = min(reference.min(), model.min()), max(reference.max(), model.max())
    span = high - low
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 11.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.096, right=0.978, top=0.824 if note else 0.853, bottom=0.076, hspace=0.325, wspace=0.095)
    fig.text(0.094, 0.955, title, va="center", fontsize=21, weight="bold")
    fig.text(0.978, 0.955, parameters, va="center", ha="right", fontsize=18)
    handles = [Line2D([], [], color=INK, lw=3.2, label=r"Craig–Sulem reference $\eta$ ($M=6$)"),
               Line2D([], [], color=SKY, lw=2.8, ls=DASH, label=r"Learned surrogate $\eta_\theta$")]
    fig.legend(handles=handles, ncol=len(handles), loc="upper left", bbox_to_anchor=(0.083, 0.935))
    if note:
        fig.text(0.094, 0.872, note, color=GRAY, fontsize=14)
    for i, (ax, t, ref, pred) in enumerate(zip(axes.flat, times, reference, model, strict=True)):
        ax.axhline(0, color=LIGHT, lw=1.2, zorder=0)
        # Shade the water below the reference surface, down to the bottom of the panel.
        ax.fill_between(x, ref, low - 0.08 * span, color=SKY, alpha=0.16, lw=0)
        ax.plot(x, ref, color=INK, lw=3.2)
        ax.plot(x, pred, color=SKY, lw=2.8, ls=DASH)
        label = f"$t={t:g}$" + ("   M6 crest" if t == crest_time else "")
        panel_title(ax, ascii_lowercase[i], label, size=16)
        detail = "Initial state"
        if t:
            error = float(np.linalg.norm(pred - ref) / np.linalg.norm(ref))
            value = scientific(error) if error < 0.001 else f"{error:.2g}"
            detail = rf"Rel. $L^2$ error  ${value}$"
            zoom(ax, x, ref, pred)
        ax.text(1, 1.045, detail, transform=ax.transAxes, ha="right", va="bottom", fontsize=14, color=GRAY)
        ax.spines["left"].set_bounds(low - 0.08 * span, high + 0.08 * span)
    axes[0, 0].set_ylim(low - 0.08 * span, high + 0.815 * span)
    ticks = MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    axes[0, 0].set_yticks(ticks[(ticks >= low - 1e-12) & (ticks <= high + 1e-12)])
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\eta$", y=0.31)
    for ax in axes[-1]:
        domain(ax)
    save(fig, stem)


def profile_labels(fig: Figure, envelope: bool) -> None:
    fig.supxlabel(r"Position $x$", y=.011, fontsize=8.5)
    fig.supylabel(r"Surface elevation $\eta$", x=.006, y=.49, fontsize=8.5)
    handles = [Line2D([], [], color=INK, lw=1.5, label=r"M6 reference $\eta$"),
               Line2D([], [], color=SKY, lw=1.25, ls=DASH, label=r"Surrogate $\eta_\theta$")]
    if envelope:
        handles.append(Line2D([], [], lw=1, color=RED, ls=":", label="Benjamin–Feir envelope"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), borderaxespad=.35,
               handletextpad=.5, columnspacing=1.7, fontsize=8.3)


def compact_profiles(row: int, panels: np.ndarray, family: str, title: str, depth: float,
                     times: np.ndarray, reference: np.ndarray, model: np.ndarray) -> None:
    """Use the same spatial scales and error labels in the overview and six-frame views."""
    nx = reference.shape[-1]
    x = PERIOD * np.arange(nx) / nx
    low, high = min(reference.min(), model.min()), max(reference.max(), model.max())
    envelope = None
    if family == "benjamin_feir":
        spectrum = np.fft.rfft(reference)
        k = np.arange(spectrum.shape[-1])
        envelope = abs(np.fft.ifft(2 * spectrum * ((7 <= k) & (k <= 19)), n=nx))
        high = max(high, envelope.max())
    margin = .08 * (high - low)
    ticks = MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]).tick_values(low, high)
    ticks = ticks[(ticks >= low) & (ticks <= high)]
    event = {"stokes": 3, "tanaka": 2, "benjamin_feir": 4, "jonswap_tma": 3}[family]
    selected = {0: panels[0], event: panels[1], 5: panels[2]}
    fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.62))
    fig.subplots_adjust(left=.10, right=.982, bottom=.125, top=.69, wspace=.105, hspace=1.25)
    profile_labels(fig, envelope is not None)
    for i, (t, ref, pred) in enumerate(zip(times, reference, model, strict=True)):
        if t:
            diff = pred - ref
            relative = np.linalg.norm(diff) / np.linalg.norm(ref), np.max(abs(diff)) / np.max(abs(ref))
            l2, linf = [scientific(float(e)) if e < .001 else f"{e:.3g}" for e in relative]
            detail = rf"$L_2={l2}$" + "\n" + rf"$L_\infty={linf}$"
        else:
            detail = f"$h={depth:.3g}$"
        views = [axes.flat[i]]
        if i in selected:
            views.append(selected[i])
        for view, ax in enumerate(views):
            overview = view == 1
            ax.axhline(0, color=LIGHT, lw=.55, zorder=0)
            ax.fill_between(x, ref, low - margin, color=SKY, alpha=.13, lw=0)
            ax.plot(x, ref, color=INK, lw=1.2)
            ax.plot(x, pred, color=SKY, lw=1.05, ls=(0, (2.3, 1.8)))
            if envelope is not None:
                ax.plot(x, envelope[i], color=RED, lw=1, ls=":")
            ax.set_xticks([0, np.pi, PERIOD], ["0", r"$\pi$", r"$2\pi$"])
            ax.set_yticks(ticks)
            ax.set(xlim=(0, PERIOD), ylim=(low - margin, high + margin))
            ax.tick_params(labelleft=ax.get_subplotspec().is_first_col(), labelbottom=ax.get_subplotspec().is_last_row(),
                           length=2.2, width=.78, labelsize=7.6, pad=2.5)
            y = 1.27 if overview else 1.73
            if overview:
                label = f"({ascii_lowercase[row]})  {title}" if not t else (f"$t={t:g}$" if i == event else "")
            else:
                label = f"({ascii_lowercase[i]})  $t={t:g}$"
                if t:
                    zoom(ax, x, ref, pred, compact=True)
                else:
                    ax.text(0, 1.18, title, transform=ax.transAxes, va="bottom", fontsize=9.2, weight="bold")
            ax.text(0, y, label, transform=ax.transAxes, va="center", weight="bold", fontsize=8.5)
            ax.text(1, y, detail, transform=ax.transAxes, va="center", ha="right", linespacing=1.12,
                    color=BLUE if t else GRAY, fontsize=7.7)
    save(fig, f"profiles/profile-snapshots-{family.replace('_', '-')}-severe")
