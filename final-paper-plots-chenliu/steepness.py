"""Plot terminal surface errors inside and outside each family's training range."""
import csv
from pathlib import Path

import numpy as np
from matplotlib.ticker import LogLocator, NullLocator

from style import BLUE, DATA, FAMILIES, GREEN, INK, RED, SKY, WIDTH, panel_title, plt, save

PANEL = DATA / "fb384_projected/epoch10/activation_precision/steepness_T200"
EXPANSION = PANEL / "ood512"
# The green span is the family-wide envelope. Benjamin–Feir also has mode-specific constraints.
AXES = {
    "stokes": (r"Carrier steepness $ka$", (.03, .25), (.005, .295), [.03, .08, .15, .20, .25, .28]),
    "tanaka": (r"Relative crest height $\alpha$", (.10, .45), (.035, .535), [.05, .10, .20, .30, .40, .45, .51]),
    "benjamin_feir": (r"Carrier steepness $\epsilon_c$", (.05, .13), (.028, .157), [.03, .05, .07, .09, .11, .13, .15]),
    "jonswap_tma": (r"Per-direction RMS slope $s$", (.04, .06), (.017, .083), [.02, .03, .04, .05, .06, .07, .08]),
}
METHODS = ("M2", "M3", "M4", "ema")


def median(values: np.ndarray) -> float:
    return float(np.median(values)) if values.size else np.nan


def scores(folder: Path, family: str) -> tuple[np.ndarray, ...]:
    """Compute errors for one draw against its own T=200 reference."""
    with np.load(folder / f"{family}.npz") as inputs:
        levels, groups = inputs["level"], inputs["group"]
        if "terminal" in inputs:
            truth, drift, valid = inputs["terminal"], inputs["drift"], inputs["valid"]
        else:
            with np.load(folder / f"{family}_M6_0.npz") as a, np.load(folder / f"{family}_M6_1.npz") as b:
                truth, drift, valid = (np.concatenate([a[k], b[k]]) for k in ("terminal", "drift", "valid"))
    errors = np.full((len(METHODS), len(levels)), np.nan)
    for method, row in zip(METHODS, errors, strict=True):
        with np.load(folder / f"{family}_{method}.npz") as data:
            keep = valid & data["valid"]
            row[keep] = (np.linalg.norm(data["terminal"][keep] - truth[keep], axis=1)
                         / np.linalg.norm(truth[keep], axis=1))
    return np.repeat(folder.name, len(levels)), groups, levels, drift, valid, errors


def summarize(family: str, expanded: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pool the pilot and the expanded panel, retaining individual ratios."""
    draws = [scores(PANEL, family)]
    if expanded:
        draws.append(scores(EXPANSION, family))
        if (EXPANSION / "extra" / f"{family}.npz").is_file():
            draws.append(scores(EXPANSION / "extra", family))
    source, groups, levels, drift, valid, errors = (
        np.concatenate(rows, axis=-1) for rows in zip(*draws, strict=True)
    )
    fresh = source != PANEL.name
    expected = 256 if family.startswith("benjamin_feir") else 512
    if expanded and (fresh & valid).sum() != expected:
        raise ValueError(f"{family} needs {expected} new M6 references before rendering")
    # Half-open slope bins of width 0.01, split exactly at both training limits.
    bins = np.searchsorted(np.arange(2, 9) / 100, levels, side="right") if family == "jonswap_tma" else levels
    ratios = errors[-1] / errors[1]
    paired = np.isfinite(ratios)
    common = np.isfinite(errors).all(axis=0)
    lo, hi = AXES[family.removesuffix("_wide")][1]
    region = np.where(levels < lo, "below", np.where(levels > hi, "above", "within"))
    with (PANEL / f"{family}_cases.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("source", "group", "steepness", "range", "M6_peak_drift", "M6_valid", *METHODS, "ema_over_M3"))
        writer.writerows(zip(source, groups, levels, region, drift, valid.astype(int), *errors, ratios, strict=True))

    points = []
    with (PANEL / f"{family}_summary.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("range", "median_level", "cases", "M6_valid", "paired", "wins", "median_ratio",
                         "all_methods", *(f"{m}_median" for m in METHODS)))
        regions = ["below", "within", "above"]
        if expanded:
            regions.extend(["new_below", "new_above"])
        for band in [*np.unique(bins), *regions]:
            pooled = isinstance(band, str)
            select = region == band.removeprefix("new_") if pooled else bins == band
            if pooled and band.startswith("new_"):
                select &= fresh
            keep = select & paired
            mask = select & common
            x = median(levels[select])
            relative = median(ratios[keep])
            absolute = [median(row[mask]) for row in errors]
            writer.writerow((band if pooled else "level", x, select.sum(), valid[select].sum(), keep.sum(),
                             (ratios[keep] < 1).sum(), relative, mask.sum(), *absolute))
            if not pooled:
                # A lone wave still appears as a dot, but cannot define a trend.
                points.append((x, relative if keep.sum() >= 2 else np.nan,
                               *(absolute if mask.sum() >= 2 else [np.nan] * len(METHODS))))
    print(f"{family} {valid.sum()}/{len(levels)} references, {paired.sum()} comparisons")
    return levels[paired], ratios[paired], np.asarray(points)


def render(*, expanded: bool = True) -> None:
    ratios, ratio_axes = plt.subplots(2, 2, figsize=(WIDTH, 9.0), sharey=True)
    absolute, error_axes = plt.subplots(2, 2, figsize=(WIDTH, 9.0))
    series = (
        dict(color="#979797", marker="o", mfc="white", mew=1.7, ms=6.5, lw=2.0),
        dict(color="#585858", marker="s", mfc="white", mew=1.7, ms=6.3, lw=2.1),
        dict(color=INK, marker="^", mfc="white", mew=1.7, ms=7, lw=2.0),
        dict(color=BLUE, marker="*", mec="white", mew=.65, ms=14, lw=2.7, zorder=5),
    )
    for (family, title), letter, ax, err in zip(FAMILIES, "abcd", ratio_axes.flat, error_axes.flat, strict=True):
        label, bounds, limits, ticks = AXES[family]
        if family == "tanaka":
            title = "Tanaka, single crest"
        for panel in (ax, err):
            panel_title(panel, letter, title)
            panel.set(xlabel=label, xlim=limits, xticks=ticks, yscale="log")
            panel.yaxis.set_major_locator(LogLocator(base=10, numticks=9 if panel is ax else 6))
            panel.yaxis.set_minor_locator(NullLocator())
            panel.margins(y=.20 if panel is err and family == "benjamin_feir" else .12)
        sweeps = [family, "benjamin_feir_wide"] if family == "benjamin_feir" else [family]
        samples = [summarize(sweep, expanded) for sweep in sweeps]
        if family == "benjamin_feir":
            # Connect only the two measured endpoints. The spacing changes between them.
            narrow, wide = (sample[2] for sample in samples)
            for col, style in enumerate((series[-1], *series), start=1):
                left = narrow[np.isfinite(narrow[:, col])][-1]
                right = wide[np.isfinite(wide[:, col])][0]
                (ax if col == 1 else err).plot([left[0], right[0]], [left[col], right[col]],
                                               ls=(0, (2.2, 1.5)), color=style["color"], lw=style["lw"], zorder=1.5)
        for levels, values, points in samples:
            ax.plot(points[:, 0], points[:, 1], label="Median ratio", **series[-1])
            ax.scatter(levels, values, color=SKY, alpha=.26, s=16, linewidths=0, label="Individual wave")
            for data, style, name in zip(points[:, 2:].T, series, ("M2", "M3", "M4", r"Surrogate $G_\theta$"), strict=True):
                err.plot(points[:, 0], data, label=name, **style)
        ax.axhline(1, color=RED, ls="--", lw=1.8, label="Equal errors", zorder=1)
        for panel in (ax, err):
            panel.axvspan(*bounds, color=GREEN, lw=0, zorder=0, label="Family training range")
            if family == "benjamin_feir":
                panel.text(.34, .94, r"$\Delta n=1$", transform=panel.transAxes, fontsize=14, va="top", ha="center")
                panel.text(.84, .94, r"$\Delta n=n_c/3$", transform=panel.transAxes, fontsize=14, va="top", ha="center")

    ratios.supylabel(r"Surrogate error / M3 error in $\eta$ at $T=200$", x=.012, fontsize=17)
    absolute.supylabel(r"Median relative error in $\eta$ at $T=200$", x=.012, fontsize=17)
    for fig, stem in ((ratios, "steepness-vs-M3"), (absolute, "error-vs-steepness")):
        handles, labels = fig.axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=len(labels), loc="upper center", bbox_to_anchor=(.52, .995))
        fig.subplots_adjust(left=.115, right=.976, bottom=.10, top=.862, hspace=.51,
                            wspace=.12 if fig is ratios else .26)
        save(fig, stem)


if __name__ == "__main__":
    render()
