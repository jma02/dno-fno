"""Wave examples and the near-median and severe cases for the epoch-10 EMA."""

import json
from string import ascii_lowercase

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MaxNLocator

from scripts.held_out_figures import profile_snapshots
from style import (
    BLUE, DATA, FAMILIES, GRAY, INK, LIGHT, PANEL, RED, SKY, WIDTH, panel_title, plt, save, scientific,
)

SNAPSHOTS = PANEL / "s004_c45_had0_normuon_fb_d384_e10_f32"
# Row in the reference archive, saved times, event time and labels.
SEVERE = {
    "stokes": (23, (0, 40, 80, 127.2, 160, 200), 127.2, "Steepest face", "Steep travelling wave"),
    "tanaka": (3, (0, 0.8, 1.11, 1.6, 3.2, 200), 1.11, "Peak collision", "Head-on collision"),
    "benjamin_feir": (0, (0, 40, 80, 120, 153.58, 200), 153.58, "Peak envelope", "Wave-packet focusing"),
    "jonswap_tma": (27, (0, 40, 80, 101.6, 160, 200), 101.6, "Highest crest", "Extreme crest"),
}
PERIOD = 2 * np.pi
DASH = (0, (3.0, 2.2))


def domain(ax: Axes) -> None:
    ax.set(xlim=(0, PERIOD), xlabel="Position $x$")
    ax.set_xticks(np.linspace(0, PERIOD, 5), ["0", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])


def examples() -> None:
    source = DATA / "twoway_x2_dataset_20261124/arrays"
    eta, depth, time, x = (np.load(source / f"{key}.npy", mmap_mode="r") for key in ("eta", "depth", "time", "x"))
    rows = (("Stokes", "deep water", 3597666), ("Stokes", "finite depth", 441223),
            ("Tanaka", "single crest", 4319400), ("Tanaka", "three crests", 19088800),
            ("Benjamin–Feir", "initial", 9801400), ("Benjamin–Feir", "modulated", 9801599),
            ("JONSWAP/TMA", "finite depth", 13394700), ("JONSWAP/TMA", "deep water", 14294300))
    fig, axes = plt.subplots(4, 2, figsize=(WIDTH, 10.7), sharex=True)
    fig.subplots_adjust(left=0.092, right=0.982, top=0.946, bottom=0.084, hspace=0.59, wspace=0.206)
    for ax, letter, (family, description, row) in zip(axes.flat, ascii_lowercase[:8], rows, strict=True):
        profile, h = np.asarray(eta[row], float), float(depth[row])
        details = [f"$h={h:.3g}$"]
        if family == "Stokes":
            details.insert(0, f"$k={1 + np.argmax(abs(np.fft.rfft(profile))[1:])}$")
        if description == "single crest":
            details.append(f"$a/h={profile.max() / h:.2f}$")
        if family in ("Benjamin–Feir", "JONSWAP/TMA"):
            details.append(f"$t={time[row]:.3g}$")
        panel_title(ax, letter, f"{family}, {description}", size=16)
        ax.text(1, 1.075, "   ".join(details), transform=ax.transAxes, ha="right", va="bottom", color=GRAY, fontsize=14)
        ax.axhline(0, color=LIGHT, lw=1.2, zorder=0)
        ax.fill_between(x, profile, 0, color=SKY, alpha=0.16, lw=0)
        ax.plot(x, profile, color=BLUE)
        ax.yaxis.set_major_locator(MaxNLocator(3, steps=[1, 2, 2.5, 5, 10]))
        ax.margins(y=0.13)
    # Keep the scale fixed as the Benjamin–Feir modulation grows.
    limits = [ax.get_ylim() for ax in axes[2]]
    for ax in axes[2]:
        ax.set_ylim(min(lo for lo, _ in limits), max(hi for _, hi in limits))
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\eta$")
    for ax in axes[-1]:
        domain(ax)
    save(fig, "profiles/wave-profile-examples")


def interpolate(profile: np.ndarray, points: np.ndarray) -> np.ndarray:
    coefficients = np.fft.rfft(profile) / profile.size
    coefficients[1:-1] *= 2
    return np.real(np.exp(1j * np.outer(points, np.arange(coefficients.size))) @ coefficients)


def zoom(ax: Axes, x: np.ndarray, ref: np.ndarray, prediction: np.ndarray) -> None:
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
    left = float(np.clip(centre / PERIOD - 0.16, 0.027, 0.653))
    inset = ax.inset_axes((left, 0.63, 0.32, 0.228))
    inset.plot(window, a, color=INK)
    inset.plot(window, b, color=SKY, ls=DASH)
    lo, hi = min(a.min(), b.min()), max(a.max(), b.max())
    inset.set(xlim=(window[0], window[-1]), ylim=(lo - 0.23 * (hi - lo), hi + 0.23 * (hi - lo)),
              xticks=[], yticks=[])
    for spine in inset.spines.values():
        spine.set(visible=True, color="#767676", linewidth=1.1)
    inset.text(0.5, 1.07, rf"Max. gap  ${scientific(worst)}$", ha="center", va="bottom",
               color=GRAY, fontsize=13, transform=inset.transAxes)
    point = (centre % PERIOD, interpolate(ref, np.array([centre]))[0])
    ax.add_artist(ConnectionPatch(point, (0.5, 0), ax.transData, inset.transAxes,
                                  color="#767676", lw=1.3, shrinkA=5, zorder=1))
    ax.plot(*point, "o", ms=11, mfc="none", mec=RED, mew=1.65, zorder=5, clip_on=False)


def snapshots(severe: bool) -> None:
    suffix = "-severe" if severe else ""
    surrogate = dict(np.load(SNAPSHOTS / f"profile_snapshots{suffix}.npz"))
    for family, title in FAMILIES:
        case, times, peak, event, description = SEVERE[family]
        archive = PANEL / f"{family}_trajs.npz"
        if not severe:
            errors = json.loads((SNAPSHOTS / f"{family}.json").read_text())["orders"]["hero"]["terminal_eta_errors"]
            case = int(np.argsort(errors)[len(errors) // 2])
            times = (0, 40, 80, 120, 160, 200)
            description = "Near-median test case"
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
        draw_snapshots(f"profiles/profile-snapshots-{family.replace('_', '-')}{suffix}",
                       f"{title}  ·  {description}", f"$h={depth:.3g}$", np.asarray(times), reference, model,
                       peak if severe else None, event, carrier_envelope=severe and family == "benjamin_feir")


def held_out_snapshots() -> None:
    for family in ("focused", "hump"):
        for group, (case, times, ref, model) in profile_snapshots(family).items():
            parameters = rf"$h={case['depth']:.3g}$"
            note = ""
            if family == "focused":
                regime = "Finite depth" if group == "finite" else "Deep water"
                title = f"Focused wave group {case['case_id']}  ·  {regime}"
                parameters += rf"    $k_p={case['peak_wavenumber']:.3g}$    $k_p A={case['peak_wavenumber'] * case['amplitude']:.2f}$"
                note = (rf"All 32 M6 references remain valid through $t=53.6$. "
                        rf"For this case the last valid frame is at $t={case['last_valid_t']:g}$.")
            else:
                title = "Gaussian hump released from rest  ·  Shallow water"
                parameters += rf"    $\sigma={case['width']:.3g}$    $A={case['amplitude']:.3g}$"
            draw_snapshots(f"profiles/{family}-profiles-{group}", title, parameters, times, ref, model,
                           case.get("crest_t"), "M6 crest", note=note)


def draw_snapshots(stem: str, title: str, parameters: str, times: np.ndarray, reference: np.ndarray,
                   model: np.ndarray, peak: float | None, event: str, *, carrier_envelope: bool = False,
                   note: str = "") -> None:
    nx = reference.shape[-1]
    x = PERIOD * np.arange(nx) / nx
    low, high = min(reference.min(), model.min()), max(reference.max(), model.max())
    envelope = None
    if carrier_envelope:
        spectrum = np.fft.rfft(reference)
        k = np.arange(spectrum.shape[-1])
        envelope = abs(np.fft.ifft(2 * spectrum * ((7 <= k) & (k <= 19)), n=nx))
        high = max(high, envelope.max())
    span = high - low
    fig, axes = plt.subplots(3, 2, figsize=(WIDTH, 11.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.096, right=0.978, top=0.824 if note else 0.853, bottom=0.076, hspace=0.325, wspace=0.095)
    fig.text(0.094, 0.955, title, va="center", fontsize=21, weight="bold")
    fig.text(0.978, 0.955, parameters, va="center", ha="right", fontsize=18)
    handles = [Line2D([], [], color=INK, lw=3.2, label=r"Craig–Sulem reference $\eta$ ($M=6$)"),
               Line2D([], [], color=SKY, lw=2.8, ls=DASH, label=r"Learned surrogate $\eta_\theta$")]
    if envelope is not None:
        handles.append(Line2D([], [], color=RED, lw=2, ls=":", label="M6 carrier envelope"))
    fig.legend(handles=handles, ncol=len(handles), loc="upper left", bbox_to_anchor=(0.083, 0.935))
    if note:
        fig.text(0.094, 0.872, note, color=GRAY, fontsize=14)
    for i, (ax, t, ref, pred) in enumerate(zip(axes.flat, times, reference, model, strict=True)):
        ax.axhline(0, color=LIGHT, lw=1.2, zorder=0)
        if envelope is not None:
            ax.plot(x, envelope[i], color=RED, lw=2, ls=":")
        ax.plot(x, ref, color=INK, lw=3.2)
        ax.plot(x, pred, color=SKY, lw=2.8, ls=DASH)
        label = f"$t={t:g}$" + (f"   {event}" if t == peak else "")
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
