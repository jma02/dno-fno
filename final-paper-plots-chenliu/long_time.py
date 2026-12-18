"""Plot the T=1000 comparison and last finite frames of the failed surrogate cases."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.patches import Patch
from pypdf import PdfWriter

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))

from comparisons import PROJECTED_RUN, runtime_legend, runtime_panel  # noqa: E402
from scripts.held_out_figures import runtime_seconds  # noqa: E402
from mode_balance import RC  # noqa: E402
from style import BLUE, DATA, FAMILIES, GRAY, OUT, RED, WIDTH, panel_title, plt, save  # noqa: E402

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
    """Use the common cases for accuracy and the full family for survival."""
    accuracy, err_axes = plt.subplots(2, 2, figsize=(WIDTH, 8.5), sharex=True)
    survival, rate_axes = plt.subplots(2, 2, figsize=(WIDTH, 8.5))
    cs_color = "#828282"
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

        ax = rate_axes.flat[i]
        panel_title(ax, letter, title)
        rates = counts / len(scores[-1]["simulation_ids"])
        bars = ax.bar([*METHODS[:-1], r"$G_\theta$"], rates, width=.68, color=[cs_color] * 5 + [BLUE])
        labels = ax.bar_label(bars, labels=[f"{r:.2%}" if r < 1 else "100%" for r in rates],
                              padding=4, fontsize=13, bbox=dict(facecolor="white", edgecolor="none", pad=1))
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
        ax.set(xlim=(57, 167), xticks=np.arange(60, 161, 20))
    runtime_legend(accuracy, show_m6=False)
    accuracy.supxlabel("RTX 6000 Ada benchmark (ms per 1,000 steps)", y=0.018, fontsize=17)
    accuracy.supylabel(r"Median relative $L^2$ error in $\eta$ at $T=1000$", x=0.012, y=0.49, fontsize=17)
    save(accuracy, "accuracy-vs-runtime-T1000")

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
                extended = key in continuations
                if extended:
                    archived, reason, stop = continuations[key]
                    censored[i, j] = archived < 0
                    cs[i, j] = stop if archived < 0 else archived - 1
                    source = "stopped" if archived < 0 else "continuation"
                if i < 5 and (not extended or reason == "dry"):
                    archived, replayed, nonfinite = replays.pop(key)
                    shifted[i, j] = archived != replayed
                    cs[i, j] = nonfinite - 1
                    source = "GPU replay" if extended else "CPU replay"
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
        fig, ax = plt.subplots(figsize=(6.5, 3.55))
        fig.subplots_adjust(left=0.104, right=0.969, top=0.975, bottom=0.154)
        frames = np.arange(1251)
        times = frames * 4 / 5
        # Stagger symbols on the closely spaced CS curves. Draw the shared surrogate on top.
        styles = (
            ("#347957", "-", ""),
            ("#178C92", "-", "s"),
            ("#775387", "-.", ""),
            ("#B36D0D", "-", "^"),
            (RED, "-", "o"),
            (GRAY, "--", ""),
        )
        ax.step(times, len(keys) - np.searchsorted(np.sort(model), frames), where="post",
                label=r"Learned surrogate $G_\theta$", color=BLUE, lw=1.85, zorder=3)
        for order, (ends, (color, line, marker)) in enumerate(zip(cs, styles, strict=True), 1):
            counts = len(keys) - np.searchsorted(np.sort(ends), frames)
            ax.step(times, counts, where="post", label=f"$M={order}$", color=color, ls=line, lw=1.22,
                    marker=marker, ms=3.5, mfc="white", mew=0.85, markevery=(330 + 19 * order, 122))
        ax.set(xlim=(0, 1000), ylim=(-5, 319), xticks=np.arange(0, 1001, 200), yticks=np.arange(0, 301, 50),
               xlabel=r"Time $t$", ylabel="Trajectories still finite")
        ax.legend(loc="upper right", handlelength=2.3, handletextpad=0.55, labelspacing=0.52, fontsize=9.3)
        save(fig, "last-finite-times")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", action="store_true", help="Refresh last finite frames from full histories")
    if parser.parse_args().collect or not (FOLLOW / "fields.csv").exists():
        collect_fields()
    finite_figures()
    runtime_figures()
    with PdfWriter() as pdf:
        for stem, title in (("last-finite-times", "Last finite times by CS order"),
                            ("accuracy-vs-runtime-T1000", "Accuracy and runtime at T = 1000"),
                            ("completion-vs-runtime-T1000", "Survival rate at T = 1000")):
            pdf.append(OUT / f"{stem}.pdf", outline_item=title)
        pdf.write(OUT / "long-time-comparisons.pdf")
