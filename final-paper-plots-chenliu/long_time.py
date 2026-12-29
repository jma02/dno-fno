"""Plot accuracy and survival through T=1000 for the four test families."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator
from pypdf import PdfWriter

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from comparisons import MODEL, PROJECTED_PANEL, PROJECTED_RUN, runtime_legend, runtime_panel  # noqa: E402
from scripts.held_out_figures import runtime_seconds, test_errors  # noqa: E402
from mode_balance import RC  # noqa: E402
from style import BLUE, DATA, FAMILIES, GRAY, GREEN, OUT, RED, WIDTH, panel_title, plt, save  # noqa: E402

PANEL = PROJECTED_RUN / "test_panel_s004_1024_T1000"
FOLLOW = PANEL / "continuations"
CS_ORDERS = ("M1", "M2", "M3", "M4", "M5", "M6")


def collect_fields() -> None:
    """Inspect both fields wherever the broader validation checks failed."""
    rows = []
    for family, _ in FAMILIES:
        score = json.loads((PANEL / "scores_pad2" / f"{family}.json").read_text())
        ids = score["simulation_ids"]
        with np.load(DATA / "test_panel_s004_1024_T200" / f"{family}_trajs.npz") as short:
            np.testing.assert_array_equal(short["simulation_ids"], ids)
            depths = short["depths"]
        model, m6 = np.full((2, len(ids)), 1250, dtype=int)
        m6_survived = np.ones(len(ids), dtype=bool)
        for ends, key, size in ((model, "model", 32), (m6, "reference", 16)):
            flagged = np.isfinite(np.asarray(score[f"first_{key}_invalid_t"], float))
            for start in range(0, len(ids), size):
                cols = np.flatnonzero(flagged[start:start + size])
                if not cols.size:
                    continue
                if key == "model":
                    path = PANEL / "model" / f"{family}_{start:04d}.npz"
                    offset = 0
                else:
                    # All M6 cases passed through T=200. Tail frame zero is at t=200.8.
                    path = DATA / PANEL.name / "reference_pad2" / f"{family}_tail_{start:02d}.npz"
                    offset = 251
                with np.load(path) as f:
                    if key == "model":
                        np.testing.assert_array_equal(f["simulation_ids"], ids[start:start + size])
                    eta = f["eta"][:, cols]
                    finite = np.isfinite(eta).all(-1) & np.isfinite(f["xi"][:, cols]).all(-1)
                ends[start + cols] = offset + np.logical_and.accumulate(finite, axis=0).sum(axis=0) - 1
                if key == "reference":
                    # The bars also require positive depth, independent of the M6 energy check.
                    m6_survived[start + cols] = finite.all(axis=0) & (eta.min(axis=(0, 2)) > -depths[start + cols])
        rows.extend((family, sid, t, r, int(ok)) for sid, t, r, ok in zip(ids, model, m6, m6_survived, strict=True))
        print(f"{family}: {(model == 1250).sum()} surrogate and {(m6 == 1250).sum()} M6 finite", flush=True)
    with (FOLLOW / "finite-frames.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["family", "simulation_id", "model_last_finite_frame", "M6_last_finite_frame", "M6_survived"])
        writer.writerows(rows)


def runtime_figures(cases: list[dict[str, str]]) -> None:
    """Use the common cases for accuracy and the full family for survival."""
    comparisons = (*CS_ORDERS[:-1], "model")
    methods = (*CS_ORDERS, "model")
    accuracy, err_axes = plt.subplots(2, 2, figsize=(WIDTH, 8.5), sharex=True)
    survival, rate_axes = plt.subplots(2, 2, figsize=(WIDTH, 8.5))
    horizons, horizon_axes = plt.subplots(4, 2, figsize=(WIDTH, 9.3), sharex=True, sharey="row")
    cs_color = "#828282"
    rows = []
    for i, (family, title) in enumerate(FAMILIES):
        timing = json.loads((PROJECTED_RUN / "ada_timing_T200" / f"ada_{family}.json").read_text())
        steps = timing["families"][family]["steps"]
        seconds = runtime_seconds(timing, family)
        costs = {k: s * 1e6 / steps for k, s in seconds.items()}
        scores = [json.loads(((PANEL if name == "model" else PANEL / name) / "scores_pad2" /
                              f"{family}.json").read_text()) for name in comparisons]
        for score in scores[:-1]:
            np.testing.assert_array_equal(score["simulation_ids"], scores[-1]["simulation_ids"])
        results = [s["horizons"]["1000"] for s in scores]
        errors = np.array([r["eta_errors"] for r in results], float)
        common = np.isfinite(errors).all(axis=0)
        samples = errors[:, common]
        medians = np.median(samples, axis=1)
        letter = "abcd"[i]
        ax = err_axes.flat[i]
        runtime_panel(ax, letter, title, costs, samples)
        ax.set_ylim(medians.min() / 3, medians.max() * 6)

        # The timed runs take the 20,000 steps to T=200, so both columns share one runtime axis.
        short = test_errors(family, PROJECTED_PANEL, model=MODEL)
        both = np.concatenate([np.nanmedian(short, axis=1), medians])
        for ax, values in zip(horizon_axes[i], (short, samples), strict=True):
            runtime_panel(ax, letter, title, seconds, values, compact=True)
            ax.yaxis.set_major_locator(LogLocator(base=100, numticks=6))
            ax.set_ylim(both.min() / 9, both.max() * 9)
        horizon_axes[i, 1].set_title("", loc="left")

        ax = rate_axes.flat[i]
        panel_title(ax, letter, title)
        counts = {k: r["model_valid"] for k, r in zip(comparisons, results, strict=True)}
        counts["M6"] = sum(int(r["M6_survived"]) for r in cases if r["family"] == family)
        errors_by_method: dict[str, float] = dict(zip(comparisons, medians, strict=True))
        rows.extend((family, k, costs[k], counts[k], common.sum(), errors_by_method.get(k)) for k in methods)
        rates = np.array([counts[k] for k in methods]) / len(scores[-1]["simulation_ids"])
        bars = ax.bar([*CS_ORDERS, r"$G_\theta$"], rates, width=.68, color=[cs_color] * len(CS_ORDERS) + [BLUE])
        labels = ax.bar_label(bars, labels=[f"{r:.2%}" if r < 1 else "100%" for r in rates],
                              padding=4, fontsize=12, bbox=dict(facecolor="white", edgecolor="none", pad=1))
        labels[-1].set_color(BLUE)
        ax.get_xticklabels()[-1].set_color(BLUE)
        low, high, step = {
            "stokes": (60, 80, 5),
            "tanaka": (95, 100, 1),
            "benjamin_feir": (90, 100, 2),
            "jonswap_tma": (0, 100, 25),
        }[family]
        # Leave space for labels above bars that reach the top tick.
        top = max(high / 100, rates.max() + .13 * (high - low) / 100)
        ax.set(ylim=(low / 100, top), yticks=np.arange(low, high + 1, step) / 100)
        ax.yaxis.set_major_formatter("{x:.0%}")
        ax.tick_params(axis="x", length=0, pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E5E5E5", linewidth=.8)

    accuracy.subplots_adjust(left=0.103, right=0.985, top=0.86, bottom=0.112, hspace=0.32, wspace=0.21)
    for ax in err_axes.flat:
        ax.set(xlim=(57, 190), xticks=np.arange(60, 181, 20))
    runtime_legend(accuracy)
    accuracy.supxlabel("RTX 6000 Ada benchmark (ms per 1,000 steps)", y=0.018, fontsize=17)
    accuracy.supylabel(r"Median relative $L^2$ error in $\eta$ at $T=1000$", x=0.012, y=0.49, fontsize=17)
    save(accuracy, "accuracy-vs-runtime-T1000")

    horizons.subplots_adjust(left=0.088, right=0.99, top=0.875, bottom=0.085, hspace=0.36, wspace=0.06)
    for ax, horizon in zip(horizon_axes[0], (200, 1000), strict=True):
        ax.set(xlim=(0.8, 3.8), xticks=np.arange(1, 3.8, 0.5))
        ax.text(0.5, 1.24, f"$T={horizon}$", transform=ax.transAxes, ha="center", va="bottom", fontsize=18)
    runtime_legend(horizons)
    horizons.supxlabel("Wall-clock seconds per 20,000 steps on RTX 6000 Ada", y=0.012, fontsize=17)
    horizons.supylabel("Median relative $L$² error in $\\eta$", x=0.006, y=0.48, fontsize=17)
    save(horizons, "accuracy-vs-runtime-two-horizons")

    survival.subplots_adjust(left=.11, right=.986, top=.86, bottom=.065, hspace=.36, wspace=.22)
    survival.legend(handles=[Patch(color=cs_color, label="Craig–Sulem series"),
                             Patch(color=BLUE, label=r"Learned surrogate $G_\theta$")],
                    loc="upper center", ncol=2, bbox_to_anchor=(.5, .993))
    survival.supylabel(r"Survival rate at $T=1000$", x=.012, y=.47, fontsize=17)
    save(survival, "completion-vs-runtime-T1000")
    with (FOLLOW / "runtime-T1000.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["family", "method", "ms_per_1000_steps", "completed", "common_cases", "median_eta_error"])
        writer.writerows(rows)


def finite_figures(cases: list[dict[str, str]]) -> None:
    """Compare all methods on every initial condition through T=1000."""
    model = np.array([int(r["model_last_finite_frame"]) for r in cases])
    cs = np.full((6, len(cases)), 1250, dtype=int)
    cs[5] = [int(r["M6_last_finite_frame"]) for r in cases]
    index = {(r["family"], int(r["simulation_id"])): i for i, r in enumerate(cases)}

    # The archive gives the first failed check. Replay estimates the delay
    # from that check to the first nonfinite field if depth was lost first.
    with (FOLLOW / "replay.csv").open() as file:
        delay = {(int(r["order"]), r["family"], int(r["simulation_id"])):
                 int(r["nonfinite"]) - int(r["invalid"]) for r in csv.DictReader(file)}
    for order in range(1, 6):
        for family, _ in FAMILIES:
            score = json.loads((PANEL / f"M{order}/scores_pad2/{family}.json").read_text())
            for sid, t in zip(score["simulation_ids"], score["first_model_invalid_t"], strict=True):
                if t is not None:
                    first = round(t / .8) + delay[order, family, sid]
                    cs[order - 1, index[family, sid]] = first - 1

    # A case with last finite frame k leaves the curve at k + 1.
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(6.5, 3.55))
        fig.subplots_adjust(left=0.117, right=0.969, top=0.975, bottom=0.154)
        frames = np.arange(1251)
        times = frames * 4 / 5
        ax.axvspan(0, 200, color=GREEN, lw=0, zorder=0)
        ax.text(100, .5, "Surrogate tuning\nhorizon $T=200$", transform=ax.get_xaxis_transform(),
                ha="center", va="center", fontsize=9, color="#24583E", linespacing=1.3)

        def fraction_finite(ends: np.ndarray) -> np.ndarray:
            return (len(ends) - np.searchsorted(np.sort(ends), frames)) / len(ends)

        # Stagger symbols on the closely spaced CS curves. Draw the shared surrogate on top.
        styles = (
            ("#347957", "-", ""),
            ("#178C92", "-", "s"),
            ("#775387", "-.", ""),
            ("#B36D0D", "-", "^"),
            (RED, "-", "o"),
            (GRAY, "--", ""),
        )
        ax.step(times, fraction_finite(model), where="post",
                label=r"Learned surrogate $G_\theta$", color=BLUE, lw=1.85, zorder=3)
        for order, (ends, (color, line, marker)) in enumerate(zip(cs, styles, strict=True), 1):
            ax.step(times, fraction_finite(ends), where="post", label=f"$M={order}$", color=color, ls=line, lw=1.22,
                    marker=marker, ms=3.5, mfc="white", mew=0.85, markevery=(330 + 19 * order, 122))
        ax.set(xlim=(0, 1000), ylim=(.875, 1.005), xticks=np.arange(0, 1001, 200), yticks=np.arange(88, 101, 2) / 100,
               xlabel=r"Time $t$", ylabel="Trajectories still finite")
        ax.yaxis.set_major_formatter("{x:.0%}")
        ax.legend(loc="lower left", bbox_to_anchor=(.2, 0), handlelength=2.3, handletextpad=0.55,
                  labelspacing=0.42, fontsize=8.7)
        save(fig, "last-finite-times")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Refresh last finite frames from full histories")
    if parser.parse_args().collect or not (FOLLOW / "finite-frames.csv").exists():
        collect_fields()
    with (FOLLOW / "finite-frames.csv").open() as file:
        cases = list(csv.DictReader(file))
    finite_figures(cases)
    runtime_figures(cases)
    with PdfWriter() as pdf:
        for stem, title in (("last-finite-times", "Fraction of trajectories still finite"),
                            ("accuracy-vs-runtime-T1000", "Accuracy and runtime at T = 1000"),
                            ("completion-vs-runtime-T1000", "Survival rate at T = 1000")):
            pdf.append(OUT / f"{stem}.pdf", outline_item=title)
        pdf.write(OUT / "long-time-comparisons.pdf")
