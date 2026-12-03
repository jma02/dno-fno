"""CARBS 045 / M3 terminal surface error by initial RMS slope on the s004 panels."""
import json
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from style import BLUE, MUTED, ORANGE, TEXT_WIDTH, plt

OUT = Path(__file__).resolve().parent
OUTPUTS = OUT.parent / "outputs"
splits = (("tuning", "s004_c45_epoch1", "Validation", BLUE, "o"),
          ("test", "s004_c45", "Test", ORANGE, "^"))
families = (("stokes", "Stokes"), ("tanaka", "Tanaka"),
            ("benjamin_feir", "Benjamin–Feir"), ("jonswap_tma", "JONSWAP/TMA"))

fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH, 4.8), sharey=True)
for ax, (family, title) in zip(axes.flat, families, strict=True):
    samples = []
    for split, model, _, color, marker in splits:
        panel = OUTPUTS / f"{split}_panel_s004_32_T200"
        with np.load(panel / f"{family}_trajs.npz") as ref:
            eta = ref["truth_eta"][0]
            length = json.loads(ref["truth_protocol_json"].item())["length"]
        nx = eta.shape[-1]
        k = 2 * np.pi * np.fft.rfftfreq(nx, d=length / nx)
        derivative = np.fft.irfft(1j * k * np.fft.rfft(eta), n=nx)
        slope = np.sqrt(np.mean(derivative**2, axis=-1))
        errors = [np.asarray(json.loads((panel / source / f"{family}.json").read_text())
                             ["orders"][order]["terminal_eta_errors"])
                  for source, order in ((model, "hero"), ("classical", "3"))]
        ratio = errors[0] / errors[1]
        samples.append((slope, ratio, color, marker))
        ax.scatter(slope, ratio, s=9, color=color, marker=marker, alpha=0.38, linewidths=0)

    cuts = np.quantile(np.concatenate([s[0] for s in samples]), [0.25, 0.5, 0.75])
    for slope, ratio, color, marker in samples:
        bins = np.digitize(slope, cuts)
        masks = [bins == i for i in np.unique(bins)]
        ax.plot([np.median(slope[m]) for m in masks],
                [np.exp(np.mean(np.log(ratio[m]))) for m in masks],
                color=color, marker=marker, ms=4)
    ax.axhline(1, color=MUTED, ls="--", lw=0.8, zorder=0)
    ax.set_title(title, loc="left")
    ax.set_yscale("log")
    ax.xaxis.set_major_locator(MaxNLocator(4))

fig.legend(handles=[Line2D([], [], color=color, marker=marker, ms=4, label=name)
                    for _, _, name, color, marker in splits]
           + [Line2D([], [], color=MUTED, ls="--", label="Equal error")],
           loc="upper center", ncol=3)
fig.supxlabel(r"Initial RMS surface slope, $\langle \eta_x^2\rangle^{1/2}$", fontsize=9)
fig.supylabel(r"Terminal surface error ratio, CARBS 045 / M3", fontsize=9)
fig.subplots_adjust(top=0.88, bottom=0.13, left=0.12, right=0.98, wspace=0.13, hspace=0.33)
for extension in ("pdf", "png"):
    fig.savefig(OUT / f"carbs045-error-vs-slope.{extension}")
