"""Plot individual T=1000 epoch-10 model failures using the saved panel, without running a solver."""
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

OUT = Path(__file__).resolve().parent
PANEL = OUT.parent / "outputs/test_panel_s004_32_T1000"
sys.path.insert(0, str(OUT.parent / "final-paper-plots"))
from style import BLUE, GRID, INK, INK_2, plt  # noqa: E402

MODEL, REF = "#963554", "#206d50"
MODEL_DASH, REF_DASH = (0, (5, 3)), (0, (1.4, 2))
stability = json.loads((PANEL / "model_stability.json").read_text())

for family, summary in stability["families"].items():
    failures = [f for f in summary["failures"] if f["reason"] == "nonfinite"]
    if not failures:
        continue
    cases = [f["index"] for f in failures]
    scores = json.loads((PANEL / "scores" / f"{family}.json").read_text())
    with np.load(PANEL / "model" / f"{family}_trajs.npz") as model, \
            np.load(PANEL / "reference" / f"{family}_trajs.npz") as ref:
        times = model["times"]
        np.testing.assert_array_equal(times, ref["times"])
        np.testing.assert_array_equal(model["simulation_ids"][cases], [f["simulation_id"] for f in failures])
        np.testing.assert_array_equal(ref["simulation_ids"], scores["simulation_ids"])
        prediction, truth = model["eta"][:, cases], ref["truth_eta"][:, cases]

    rows = (len(cases) + 2) // 3
    height = 1.68 * rows + 1.87
    fig, axes = plt.subplots(rows, 3, figsize=(9.2, height), squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.085, right=0.976, bottom=0.64 / height, top=1 - 1.48 / height,
                        hspace=0.72, wspace=0.15)
    fig.text(0.085, 1 - 0.17 / height, f"{family.title()}: surface error before failure", fontsize=15,
             color=INK, va="top")
    fig.text(0.085, 1 - 0.46 / height,
             f"Epoch-10 surrogate  |  {len(cases)} of {summary['attempted']} cases became non-finite by $T=1000$",
             fontsize=9, color=INK_2, va="top")
    fig.legend(handles=[
        Line2D([], [], color=BLUE, lw=1.7, label="Relative error vs. M6"),
        Line2D([], [], color=MODEL, ls=MODEL_DASH, label="Model first non-finite"),
        Line2D([], [], color=REF, ls=REF_DASH, label="M6 first invalid"),
    ], loc="upper left", bbox_to_anchor=(0.085, 1 - 0.70 / height), borderaxespad=0, ncol=3,
       fontsize=8.5, handlelength=2.6, columnspacing=2)

    for col, (ax, failure) in enumerate(zip(axes.flat, failures)):
        i = failure["index"]
        mt, rt = failure["first_invalid_saved_t"], scores["first_reference_invalid_t"][i]
        # The failure frame itself is not a usable comparison. The initial error is zero on the log axis.
        valid = (times > 0) & (times < mt)
        if rt is not None:
            valid &= times < rt
        y = np.linalg.norm(prediction[valid, col] - truth[valid, col], axis=-1) / np.linalg.norm(truth[valid, col], axis=-1)
        ax.plot(times[valid], y, color=BLUE, lw=1.6)
        ax.plot(times[valid][-1], y[-1], "o", ms=3.3, color=BLUE)
        ax.axvline(mt, color=MODEL, ls=MODEL_DASH, lw=1.1)
        if rt is not None:
            ax.axvline(rt, color=REF, ls=REF_DASH, lw=1.2)
        group = failure["group"].replace("_", " ")
        ax.set_title(f"Case {i:02d}   /   {group}", loc="left", fontsize=10, pad=15, color=INK)
        ax.text(0, 1.018, f"Model {mt:g}", transform=ax.transAxes, color=MODEL, fontsize=8, va="bottom")
        ax.text(0.41, 1.018, f"M6 {rt:g}" if rt is not None else "M6 valid", transform=ax.transAxes,
                color=REF, fontsize=8, va="bottom")
        ax.set(xlim=(0, times[-1]), xticks=[0, 250, 500, 750, 1000], yscale="log", ylim=(1e-6, 2.2),
               yticks=[1e-6, 1e-4, 1e-2, 1])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    for ax in list(axes.flat)[len(cases):]:
        ax.set_visible(False)
    fig.supylabel(r"Relative surface error  $\|\eta_\theta-\eta_{M6}\|_2\,/\,\|\eta_{M6}\|_2$",
                  x=0.014, y=(0.64 + (height - 2.12) / 2) / height, fontsize=9)
    fig.supxlabel("Time $t$", fontsize=9, y=0.26 / height)
    fig.text(0.085, 0.07 / height, "Blue dot: last jointly valid saved frame. No error is drawn after either trajectory fails its check.",
             color=INK_2, fontsize=8)
    for extension in ("png", "pdf"):
        fig.savefig(OUT / f"nonfinite-errors-{family}-T1000.{extension}",
                    metadata={"CreationDate": None} if extension == "pdf" else None)
    plt.close(fig)
