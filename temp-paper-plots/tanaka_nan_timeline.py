"""Render Tanaka NaN times from scripts/tanaka_nan_times.py; a drift crossing is not a NaN."""
import json
import sys
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "final-paper-plots"))
from style import BLUE, GRID, INK_2, plt  # noqa: E402

records = json.loads((OUT.parent / "outputs/test_panel_s004_32_T1000/tanaka_nan_times.json").read_text())
green = "#206d50"
right = max((row.get("m6_nan_t") or row.get("m6_finite_through", 0)) for row in records.values())
right = max(1000.0, right)
fig, ax = plt.subplots(figsize=(8, 3.2))
fig.subplots_adjust(left=0.12, right=0.965, bottom=0.20, top=0.74)
fig.text(0.12, 0.94, "Tanaka  /  When each trajectory first becomes NaN", fontsize=14)
handles = [Line2D([], [], marker="o", color=BLUE, ls="", label="Neural surrogate: NaN"),
           Line2D([], [], marker="D", color=green, ls="", label="M6: NaN"),
           Line2D([], [], marker="|", ms=9, color=green, ls="", label="M6: drift limit (not NaN)")]
if any(row.get("m6_nan_t") is None for row in records.values()):
    handles.append(Line2D([], [], marker=">", mfc="white", mec=green, ls="", label="M6: no NaN yet"))
fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.112, 0.88), ncol=len(handles), fontsize=8.5,
           handlelength=1, columnspacing=1.8)
ticks = [200, 400, 600, 800, 1000]
long = right > 1300
if long:
    ax.set_xscale("log")
    ticks = [200, 300, 500, 800, 1200, 2000, 3000, 5000]
start, end = (180.0, right * 1.15) if long else (160.0, right + 60)
ax.set(xlim=(start, end), ylim=(-0.52, len(records) - 0.35), xlabel="Time $t$" + ("  (log scale)" if long else ""))
ax.set_yticks(range(len(records)), [f"Case {case}" for case in reversed(records)])
ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if t < end]))
ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
ax.xaxis.set_minor_locator(NullLocator())
ax.grid(axis="x", color=GRID, linewidth=0.6)
ax.spines["left"].set_visible(False)
ax.tick_params(axis="y", length=0, pad=8, labelsize=10)
for y, row in zip(range(len(records) - 1, -1, -1), records.values(), strict=True):
    m6 = row["m6_nan_t"]
    for idx, (t, color, marker) in enumerate(((row["nn_nan_t"], BLUE, "o"),
                                              (m6 or row["m6_finite_through"], green, "D" if m6 else ">"))):
        pos = y + (0.16 if idx == 0 else -0.16)
        ax.hlines(pos, start, t, color=color, alpha=0.25, lw=1.2)
        ax.plot(t, pos, marker=marker, ms=5.4, color=color, mfc="white" if marker == ">" else color)
        text = f"{t:.2f}" if marker != ">" else f"No NaN through {t:g}"
        left = (t - start) / (end - start) > 0.82 or marker == ">"
        ax.annotate(text, (t, pos), xytext=(-6 if left else 6, 2 if marker == ">" else 0),
                    textcoords="offset points", va="bottom" if marker == ">" else "center",
                    ha="right" if left else "left", color=color, fontsize=9)
    ax.plot(row["m6_drift_t"], y - 0.16, "|", color=green, ms=10, mew=1.3)
fig.text(0.12, 0.037, "NaN times refer to the accepted surface elevation or velocity potential; a drift crossing alone is not a NaN.",
         fontsize=8, color=INK_2)
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"tanaka-nan-timeline.{ext}", metadata={"CreationDate": None} if ext == "pdf" else None)
plt.close(fig)
