"""Plot first accepted-state NaNs on the 12 NN-failure cases. Use --watch to refresh during a run."""
import argparse
import json
import sys
import time
from pathlib import Path

from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, StrMethodFormatter

OUT = Path(__file__).resolve().parent
PANEL = OUT.parent / "outputs/test_panel_s004_32_T1000"
DATA = PANEL / "classical_nan_T2000"
sys.path.insert(0, str(OUT.parent / "final-paper-plots"))
from style import BLUE, GRID, INK_2, plt  # noqa: E402

orders = [f"M{i}" for i in range(1, 7)] + ["NN"]
colors = dict(zip(orders, ["#60896d", "#507f62", "#44785b", "#367253", "#28644a", "#164c36", BLUE], strict=True))
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--watch", action="store_true")
parser.add_argument("--family", nargs="+", choices=("stokes", "tanaka"), default=("stokes", "tanaka"))
args = parser.parse_args()
cases = json.loads((PANEL / "model_stability.json").read_text())["families"]


def draw(family: str) -> bool:
    selected = [f for f in cases[family]["failures"] if f["reason"] == "nonfinite"]
    data = {}
    for method in orders[:5]:
        path = DATA / f"{method}.json"
        if path.exists():
            r = json.loads(path.read_text())
            for c in r["cases"]:
                if c["family"] == family:
                    data[method, c["simulation_id"]] = (c["first_nan_t"], r["checked_through_t"], r["horizon"])
    for path in PANEL.glob(f"M*_{family}_*_T*/result.json"):
        r = json.loads(path.read_text())
        key = f"M{r['order']}", r["simulation_id"]
        if key in data and r["horizon"] > data[key][2]:
            data[key] = (r["first_nan_t"], r["no_nan_through_t"], r["horizon"])
    path = PANEL / f"{family}_nan_times.json"
    if path.exists():
        for c in json.loads(path.read_text()).values():
            for method, key in (("M6", "m6_nan_t"), ("NN", "nn_nan_t")):
                if c.get(key) is not None:
                    data[method, c["simulation_id"]] = (c[key], c[key], c[key])

    total = len(selected) * len(orders)
    resolved = sum(t is not None or end == horizon for t, end, horizon in data.values())
    points = [t if t is not None else end for t, end, _ in data.values()]
    log_time = max(points, default=0) > 2000
    if log_time:
        start = min(200, min(v for v in points if v > 0)*0.9)
        right = max(t if t is not None else h for t, _, h in data.values()) * 1.1
        ticks = [v for p in range(1, len(str(int(right)))+1) for v in (10**p, 2*10**p, 5*10**p) if start <= v <= right]
    else:
        start, right, ticks = 0, 2100, [0, 500, 1000, 1500, 2000]
    rows = (len(selected)+2)//3
    height = 1.98*rows + 1.58
    fig, axes = plt.subplots(rows, 3, figsize=(9.3, height), squeeze=False, sharex=True, sharey=True)
    fig.subplots_adjust(left=0.065, right=0.98, top=1-1.20/height, bottom=0.59/height, wspace=0.16, hspace=0.32)
    fig.text(0.065, 1-0.17/height, f"{family.title()}  /  Time to first NaN", va="top", fontsize=15)
    subtitle = f"{len(selected)} cases selected for NN failure by $T=1000$     |     M1–M6 vs. epoch-10 NN"
    if resolved < total:
        subtitle += f"     |     In progress: {resolved}/{total} outcomes"
    fig.text(0.065, 1-0.45/height, subtitle, va="top", fontsize=9, color=INK_2)
    keys = [Line2D([], [], color=INK_2, ls="", marker="o", ms=4, label="First NaN")]
    if any(t is None and end == h for t, end, h in data.values()):
        keys.append(Line2D([], [], color=INK_2, ls="", marker=">", mfc="white", ms=5, label="No NaN by endpoint"))
    if resolved < total:
        keys.append(Line2D([], [], color=INK_2, ls="", marker="|", ms=7, label="Checked so far; still running"))
    fig.legend(handles=keys, loc="upper left", bbox_to_anchor=(0.057, 1-0.63/height), ncol=len(keys), handlelength=1)
    for ax, failure in zip(axes.flat, selected, strict=True):
        if log_time:
            ax.set_xscale("log")
            ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
            ax.xaxis.set_minor_locator(NullLocator())
        ax.set(xlim=(start, right), ylim=(-0.55, 6.6), xticks=ticks)
        ax.set_yticks(range(7), orders[::-1])
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=2, labelleft=True)
        ax.set_title(f"Case {failure['index']:02d}  /  {failure['group'].replace('_', ' ')}", loc="left", pad=4)
        for y, method in enumerate(orders[::-1]):
            ax.get_yticklabels()[y].set_color(colors[method])
            key = (method, failure["simulation_id"])
            if key not in data:
                ax.text(0.015, y, "pending", transform=ax.get_yaxis_transform(), va="center", color=INK_2, fontsize=6.7)
                continue
            hit, end, horizon = data[key]
            event = hit is not None
            t = hit if event else end
            marker = "o" if event else (">" if end == horizon else "|")
            ax.hlines(y, start, t, color=colors[method], lw=1.1, alpha=0.42)
            ax.plot(t, y, marker, color=colors[method], mfc=colors[method] if event else "white", ms=3.8)
            left = t > (right/1.6 if log_time else 1700)
            ax.annotate(f"{t:.2f}" if event else f"{t:g}", (t, y), xytext=(-4 if left else 4, 0),
                        textcoords="offset points", va="center", ha="right" if left else "left",
                        fontsize=6.8, color=colors[method],
                        bbox=dict(pad=0.2, facecolor="white", edgecolor="none") if left else None)
    fig.supxlabel("Time $t$" + ("  (log scale)" if log_time else ""), fontsize=9, y=0.26/height)
    fig.text(0.065, 0.065/height, "Checked every 0.01 step in elevation and velocity potential. "
             "A drift threshold crossing alone is not a NaN.", color=INK_2, fontsize=8)
    for ext in ("pdf", "png"):
        path = OUT / f"classical-nan-timeline-{family}.{ext}"
        tmp = path.with_suffix(f".tmp.{ext}")
        fig.savefig(tmp, metadata={"CreationDate": None} if ext == "pdf" else None)
        tmp.replace(path)
    plt.close(fig)
    return resolved == total


seen: tuple[int, ...] = ()
while True:
    stamps = tuple(p.stat().st_mtime_ns for p in sorted([*DATA.glob("M*.json"), *PANEL.glob("*_nan_times.json"),
                                                         *PANEL.glob("M*_*_T*/result.json")]))
    if stamps != seen:
        complete = [draw(f) for f in args.family]
        seen = stamps
        if all(complete):
            break
    if not args.watch:
        break
    time.sleep(10)
