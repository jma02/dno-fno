"""Plot the T=1000 comparison and last finite frames of the failed surrogate cases."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.axes import Axes
from pypdf import PdfWriter

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from comparisons import PROJECTED_RUN, runtime_legend, runtime_panel  # noqa: E402
from scripts.held_out_figures import runtime_seconds  # noqa: E402
from mode_balance import RC  # noqa: E402
from style import BLUE, DATA, FAMILIES, GRAY, LIGHT, OUT, WIDTH, panel_title, plt, save  # noqa: E402

PANEL = PROJECTED_RUN / "test_panel_s004_1024_T1000"
FOLLOW = PANEL / "continuations"
METHODS = ("M1", "M2", "M3", "M4", "M5", "model")


def finite_frames(path: Path, indices: np.ndarray, offset: int) -> np.ndarray:
    """Last saved index with both fields finite. Ignore depth and the energy cutoff."""
    with np.load(path) as f:
        ok = np.isfinite(f["eta"][:, indices]).all(-1) & np.isfinite(f["xi"][:, indices]).all(-1)
    if not ok[0].all() or ok[-1].any() or np.any(ok[1:] & ~ok[:-1]):
        raise ValueError(f"Expected one transition from finite to nonfinite in {path}")
    return offset + (~ok).argmax(0) - 1


def collect_fields() -> None:
    """Extract the two full histories once. M6 tail frame zero is at t=200.8."""
    rows = []
    for family, _ in FAMILIES:
        score = json.loads((PANEL / "scores_pad2" / f"{family}.json").read_text())
        failures = np.isfinite(np.asarray(score["first_model_invalid_t"], float))
        ids = score["simulation_ids"]
        for start in range(0, len(ids), 32):
            cols = np.flatnonzero(failures[start:start + 32])
            if not cols.size:
                continue
            path = PANEL / "model" / f"{family}_{start:04d}.npz"
            with np.load(path) as f:
                np.testing.assert_array_equal(f["simulation_ids"], ids[start:start + 32])
            model = finite_frames(path, cols, 0)
            for half in (0, 16):
                use = (cols >= half) & (cols < half + 16)
                if use.any():
                    tail = DATA / PANEL.name / "reference_pad2" / f"{family}_tail_{start + half:02d}.npz"
                    m6 = finite_frames(tail, cols[use] - half, 251)
                    rows.extend((family, i, ids[i], t, r)
                                for i, t, r in zip(start + cols[use], model[use], m6, strict=True))
        print(f"{family}: {failures.sum()} failed surrogate cases", flush=True)
    with (FOLLOW / "fields.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["family", "index", "simulation_id", "model_last_finite_frame", "M6_last_finite_frame"])
        writer.writerows(rows)


def runtime_figures() -> None:
    """Same ICs for all six errors, full denominator for completion."""
    accuracy, err_axes = plt.subplots(2, 2, figsize=(WIDTH, 8.5), sharex=True)
    completion, count_axes = plt.subplots(2, 2, figsize=(WIDTH, 8.5), sharex=True)
    rows = []
    for i, (family, title) in enumerate(FAMILIES):
        timing = json.loads((PROJECTED_RUN / "ada_timing_T200" / f"ada_{family}.json").read_text())
        steps = timing["families"][family]["steps"]
        costs = {k: s * 1e6 / steps for k, s in runtime_seconds(timing, family).items()}
        scores = [json.loads(((PANEL if name == "model" else PANEL / name) / "scores_pad2" /
                              f"{family}.json").read_text()) for name in METHODS]
        for score in scores[:-1]:
            np.testing.assert_array_equal(score["simulation_ids"], scores[-1]["simulation_ids"])
        results = [s["horizons"]["1000"] for s in scores]
        errors = np.array([r["eta_errors"] for r in results], float)
        common = np.isfinite(errors).all(axis=0)
        samples = errors[:, common]
        counts = np.array([r["model_valid"] for r in results])
        wall = [costs[k] for k in METHODS]
        medians = np.median(samples, axis=1)
        rows.extend((family, method, t, n, common.sum(), e)
                    for method, t, n, e in zip(METHODS, wall, counts, medians, strict=True))
        letter = "abcd"[i]
        ax = err_axes.flat[i]
        runtime_panel(ax, letter, title, costs, samples)
        ax.set_ylim(medians.min() / 3, medians.max() * 6)

        ax = count_axes.flat[i]
        panel_title(ax, letter, title)
        ax.plot(wall[:-1], counts[:-1], "-o", lw=2.6, color=GRAY, ms=7.5, mfc="white", mew=2.2)
        ax.plot(wall[-1], counts[-1], "*", color=BLUE, ms=18, mec="white", mew=0.8, zorder=4)
        # Keep order labels clear of both the line and the nearby star.
        offsets = (
            ((0, 10), (-7, -23), (0, -22), (0, 10), (0, -22)),
            ((0, -22), (25, -5), (0, 10), (0, 10), (0, -22)),
            ((0, 10), (25, -4), (0, -21), (0, 10), (0, -22)),
            ((-6, 11), (7, 11), (2, 11), (0, 11), (0, 11)),
        )[i]
        for m, offset in enumerate(offsets):
            ax.annotate(f"$M={m+1}$", (wall[m], counts[m]), xytext=offset, textcoords="offset points",
                        fontsize=14, color=GRAY, ha="center")
        ax.annotate(f"{counts[-1]:,}", (wall[-1], counts[-1]), xytext=(0, -25 if i == 3 else 14),
                    textcoords="offset points", ha="center", color=BLUE)
        low, high, step = ((600, 810, 50), (992, 1007, 4), (955, 1035, 15), (1020, 1028, 4))[i]
        ax.set(ylim=(low, high), yticks=np.arange(low, min(high, 1024) + 1, step))
        ax.yaxis.set_major_formatter("{x:,.0f}")
    for fig, axes, label, name in (
        (accuracy, err_axes, r"Median relative $L^2$ error in $\eta$ at $T=1000$", "accuracy"),
        (completion, count_axes, r"Trajectories reaching $T=1000$ out of 1,024", "completion"),
    ):
        fig.subplots_adjust(left=0.103, right=0.985, top=0.86, bottom=0.112, hspace=0.32, wspace=0.21)
        for ax in axes.flat:
            ax.set(xlim=(57, 167), xticks=np.arange(60, 161, 20))
        runtime_legend(fig, show_m6=False)
        fig.supxlabel("RTX 6000 Ada benchmark (ms per 1,000 steps)", y=0.018, fontsize=17)
        fig.supylabel(label, x=0.012, y=0.49, fontsize=17)
        save(fig, f"{name}-vs-runtime-T1000")
    with (FOLLOW / "runtime-T1000.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["family", "method", "ms_per_1000_steps", "completed", "common_cases", "median_eta_error"])
        writer.writerows(rows)


def survival(ax: Axes, model: np.ndarray, series: np.ndarray, frames: np.ndarray, label: str) -> None:
    """Count trajectories finite through each observation, including their last finite frame."""
    times = frames * 4 / 5
    for ends, color, name, line, width in (
        (model, BLUE, r"Learned surrogate $G_\theta$", "-", 1.55),
        (series, GRAY, label, "--", 1.25),
    ):
        counts = len(ends) - np.searchsorted(np.sort(ends), frames)
        ax.step(times, counts, where="post", color=color, label=name, ls=line, lw=width)
    ax.set_xlim(times[0], times[-1])


def finite_figures() -> None:
    """Pair all six CS orders with each failed surrogate. Keep unfinished pairs as bounds."""
    with (FOLLOW / "fields.csv").open() as file:
        cases = list(csv.DictReader(file))
    keys = [(r["family"], int(r["simulation_id"])) for r in cases]
    model = np.array([int(r["model_last_finite_frame"]) for r in cases])
    cs = np.empty((6, len(keys)), int)
    cs[5] = [int(r["M6_last_finite_frame"]) for r in cases]
    censored = np.zeros_like(cs, bool)
    shifted = np.zeros_like(cs, bool)
    extended = np.zeros_like(cs, bool)
    replays = {}
    for name in ("replay", "dry-m1"):
        with (FOLLOW / f"{name}.csv").open() as file:
            for r in csv.DictReader(file):
                key = int(r["order"]), r["family"], int(r["simulation_id"])
                replays[key] = tuple(int(r[k]) for k in ("archived_invalid", "invalid", "nonfinite"))

    continuations = {}
    for path in FOLLOW.glob("M?.npz"):
        with np.load(path) as f:
            for j, sid in enumerate(f["simulation_ids"]):
                key = int(path.stem[1]), str(f["families"][j]), int(sid)
                continuations[key] = int(f["first_invalid_frame"][j]), str(f["reason"][j]), int(f["frame"])

    with (FOLLOW / "last-finite-times.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["order", "family", "index", "simulation_id", "model_last_finite_t",
                         "cs_last_finite_t", "cs_finite_through_t", "model_minus_cs", "source",
                         "archived_first_invalid_t", "replay_first_invalid_t"])
        for i in range(6):
            for j, (family, sid) in enumerate(keys):
                key = i + 1, family, sid
                source = "saved fields"
                archived = replayed = 0
                reason = ""
                if key in continuations:
                    extended[i, j] = True
                    archived, reason, stop = continuations[key]
                    censored[i, j] = archived < 0
                    cs[i, j] = stop if archived < 0 else archived - 1
                    source = "stopped" if archived < 0 else "continuation"
                if i < 5 and (not extended[i, j] or reason == "dry"):
                    archived, replayed, nonfinite = replays.pop(key)
                    shifted[i, j] = archived != replayed
                    cs[i, j] = nonfinite - 1
                    source = "GPU replay" if extended[i, j] else "CPU replay"
                t = cs[i, j] * 4 / 5
                writer.writerow([i + 1, family, cases[j]["index"], sid, model[j] * 4 / 5,
                                 "" if censored[i, j] else t, t,
                                 "" if censored[i, j] else (model[j] - cs[i, j]) * 4 / 5, source,
                                 archived * 4 / 5 if archived > 0 else "", replayed * 4 / 5 if replayed else ""])
            delta = model - cs[i]
            print(f"M{i+1}  model later {(delta>0).sum()}, equal {(delta==0).sum()}, "
                  f"CS later {(delta<0).sum()} ({censored[i].sum()} bounds), "
                  f"median difference {np.median(delta)*4/5:g}, shifted replays {shifted[i].sum()}")
    if replays:
        raise ValueError(f"Unpaired replays: {list(replays)}")

    # A case with last finite frame k leaves the curve at k + 1.
    with plt.rc_context(RC):
        fig, axes = plt.subplots(2, 3, figsize=(6.5, 3.85), sharex=True, sharey=True)
        fig.subplots_adjust(left=0.092, bottom=0.14, top=0.855, right=0.972, wspace=0.20, hspace=0.37)
        for i, ax in enumerate(axes.flat):
            survival(ax, model, cs[i], np.arange(1251), "Craig–Sulem series")
            ax.set(ylim=(-7, 320), xticks=[0, 500, 1000], yticks=[0, 100, 200, 300])
            ax.set_title(f"({'abcdef'[i]})   $M={i+1}$", loc="left", pad=4, fontsize=9.5)
        fig.supylabel("Trajectories still finite", fontsize=9.5, x=0.005)
        fig.supxlabel(r"Time $t$", fontsize=9.5, y=0.006)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.535, 1.01))

        tail = axes[0, 0].inset_axes([0.17, 0.185, 0.412, 0.286])
        grid = np.arange(1250, 4001)
        tail.step(grid * 4 / 5, len(keys) - np.searchsorted(np.sort(cs[0]), grid), where="post", color=GRAY, lw=0.95)
        tail.set(xlim=(1000, 3200), ylim=(-1, 54), xticks=[1000, 3000], yticks=[0, 50])
        tail.tick_params(length=1.8, pad=1.5, width=0.65, labelsize=6.6)
        for spine in tail.spines.values():
            spine.set_linewidth(0.65)
        save(fig, "last-finite-times")

        # Supplemental view of the 51 M1 continuations and their surrogate runs.
        fig, ax = plt.subplots(figsize=(3.35, 2.32))
        fig.subplots_adjust(left=0.167, bottom=0.205, top=0.865, right=0.974)
        selected = extended[0]
        survival(ax, model[selected], cs[0, selected], np.arange(625, 4001), r"CS, $M=1$")
        ax.axvline(1000, lw=0.9, color=LIGHT, ls=":", zorder=0)
        ax.set(ylim=(-1.5, 54), xticks=[500, 1000, 1500, 2000, 2500, 3000], yticks=[0, 10, 20, 30, 40, 50],
               xlabel=r"Time $t$", ylabel="Trajectories still finite")
        fig.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, bbox_to_anchor=(0.55, 1.035))
        save(fig, "last-finite-continuations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Refresh last finite frames from full histories")
    if parser.parse_args().collect or not (FOLLOW / "fields.csv").exists():
        collect_fields()
    finite_figures()
    runtime_figures()
    with PdfWriter() as pdf:
        for stem, title in (("last-finite-times", "Last finite times by CS order"),
                            ("last-finite-continuations", "M1 continuations beyond T = 1000"),
                            ("accuracy-vs-runtime-T1000", "Accuracy and runtime at T = 1000"),
                            ("completion-vs-runtime-T1000", "Completion and runtime at T = 1000")):
            pdf.append(OUT / f"{stem}.pdf", outline_item=title)
        pdf.write(OUT / "long-time-comparisons.pdf")
