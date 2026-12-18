"""Surface profiles from the test and held-out families for the epoch-10 EMA."""

from string import ascii_lowercase

import numpy as np
from matplotlib.axes import Axes
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from mode_balance import RC
from scripts.held_out_figures import TAG, profile_snapshots
from style import (
    BLUE, FAMILIES, GRAY, INK, LIGHT, OUT, PANEL, RED, SKY, WIDTH, panel_title, plt, save, scientific,
)

# Row in the reference archive and saved times.
SEVERE = {
    "stokes": (23, (0, 80, 127.2, 200)),
    "tanaka": (3, (0, 1.11, 3.2, 200)),
    "benjamin_feir": (0, (0, 80, 153.58, 200)),
    "jonswap_tma": (27, (0, 80, 101.6, 200)),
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


ProfileRow = tuple[str, str, float, np.ndarray, np.ndarray, np.ndarray]


def snapshots() -> None:
    """Load the four examples, including events saved between regular output frames."""
    rows = []
    surrogate = dict(np.load(PANEL / TAG / "profile_snapshots-severe.npz"))
    for family, title in FAMILIES:
        case, times = SEVERE[family]
        archive = PANEL / f"{family}_trajs.npz"
        if family == "benjamin_feir":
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
        rows.append((family, title, depth, np.asarray(times), reference, model))
    profile_grid("four-families", rows)


def held_out_snapshots() -> None:
    focused = profile_snapshots("focused", compact=True)
    hump = profile_snapshots("hump", compact=True)
    rows = []
    for family, title, data in (
        ("focused", "Focused waves (finite depth)", focused["finite"]),
        ("focused", "Focused waves (deep water)", focused["deep"]),
        ("hump", "Gaussian hump (shallow water)", hump["shallow"]),
    ):
        case, times, ref, model = data
        rows.append((family, title, case["depth"], times, ref, model))
    profile_grid("ood-families", rows)


def profile_grid(stem: str, rows: list[ProfileRow]) -> None:
    with plt.rc_context(RC):
        height, bottom, top = (4.3, .104, .847) if len(rows) == 4 else (3.4, .132, .806)
        fig, axes = plt.subplots(len(rows), 4, figsize=(6.5, height), sharex=True, sharey="row")
        fig.subplots_adjust(left=.093, right=.984, bottom=bottom, top=top, hspace=.72, wspace=.115)
        fig.supxlabel(r"Position $x$", y=.01, fontsize=8.5)
        fig.supylabel(r"Surface elevation $\eta$", x=.004, y=.49, fontsize=8.5)
        handles = [Line2D([], [], color=INK, lw=1.4, label=r"M6 reference $\eta$"),
                   Line2D([], [], color=SKY, lw=1.2, ls=DASH, label=r"Surrogate $\eta_\theta$")]
        if any(row[0] == "benjamin_feir" for row in rows):
            handles.append(Line2D([], [], lw=1, color=RED, ls=":", label="Benjamin–Feir envelope"))
        fig.legend(handles=handles, loc="upper center", ncol=len(handles), borderaxespad=.35, handletextpad=.5,
                   columnspacing=1.7, fontsize=8.3)
        for row, data in enumerate(rows):
            profile_row(row, axes[row], *data)
        save(fig, f"profiles/{stem}")


def profile_row(row: int, panels: np.ndarray, family: str, title: str, depth: float,
                times: np.ndarray, reference: np.ndarray, model: np.ndarray) -> None:
    """Keep the surface elevation scale fixed within each wave family."""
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
    panels[0].set(ylim=(low - margin, high + margin), yticks=ticks)
    panels[0].set_xticks([0, np.pi, PERIOD], ["0", r"$\pi$", r"$2\pi$"])
    panels[0].set_xlim(0, PERIOD)
    for i, (ax, t, ref, pred) in enumerate(zip(panels, times, reference, model, strict=True)):
        ax.axhline(0, color=LIGHT, lw=.55, zorder=0)
        ax.fill_between(x, ref, low - margin, color=SKY, alpha=.13, lw=0)
        ax.plot(x, ref, color=INK, lw=.94)
        ax.plot(x, pred, color=SKY, lw=.84, ls=(0, (2.25, 1.75)))
        if envelope is not None:
            ax.plot(x, envelope[i], color=RED, lw=.95, ls=":")
        ax.tick_params(length=2, width=.75, labelsize=7.5, pad=2.5)
        if not t:
            name, _, depth_label = title.partition(" (")
            ax.text(0, 1.39, f"({ascii_lowercase[row]})  {name}", transform=ax.transAxes,
                    va="center", weight="bold", fontsize=8 if depth_label else 8.5)
            if depth_label:
                ax.text(0, 1.14, "(" + depth_label, transform=ax.transAxes, va="center", fontsize=7.6)
                ax.text(1, 1.39, "$t=0$", transform=ax.transAxes, va="center", ha="right", fontsize=7.8)
            else:
                ax.text(0, 1.14, "$t=0$", transform=ax.transAxes, va="center", fontsize=7.8)
            ax.text(1, 1.14, f"$h={depth:.3g}$", transform=ax.transAxes, va="center", ha="right",
                    color=GRAY, fontsize=7.6)
            continue
        diff = pred - ref
        relative = np.linalg.norm(diff) / np.linalg.norm(ref), np.max(abs(diff)) / np.max(abs(ref))
        l2, linf = [scientific(float(e)) if e < .001 else f"{e:.3g}" for e in relative]
        detail = rf"$L_2={l2}$" + "\n" + rf"$L_\infty={linf}$"
        ax.text(0, 1.26, f"$t={t:g}$", transform=ax.transAxes, va="center", fontsize=8.2)
        ax.text(1, 1.26, detail, transform=ax.transAxes, va="center", ha="right",
                linespacing=1.12, color=BLUE, fontsize=7.6)
