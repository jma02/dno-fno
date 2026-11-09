"""Figures 14a-d: the steep-Stokes dataset (outputs/paper_dataset_stokes_steep_20261104/arrays).

14a  Steepness k a and coverage over wavenumber, old vs new Stokes block (random row sample).
14b  One steep training wave per new parameter group: eta and G(eta)xi over two wavelengths.
14c  T = 200 M6 truth audit of the riskiest new states: no grid-scale ringing.
14d  Epoch-37 hero terminal error at T = 200 per group, old vs new test split; --retrained adds a second model.

    uv run --no-sync python paper-plots/plot_steep_stokes_dataset.py
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/dno-fno-mpl")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper-plots/figures"
DATA = ROOT / "outputs/steep_stokes_figures_20261105"
OLD = ROOT / "outputs/paper_dataset_full_equal_tanaka_hard128_20260918/arrays"
NEW = ROOT / "outputs/paper_dataset_stokes_steep_20261104/arrays"
STOKES_ROWS = 3_686_400  # Stokes is the first family block in both datasets
GROUPS = {  # label, color; low = removed, moderate = kept, steep = added
    "finite_low": ("Finite depth, low (removed)", "#b9bec4"),
    "deep_low": ("Deep water, low (removed)", "#878d94"),
    "finite_moderate": ("Finite depth, moderate", "#86b6ef"),
    "deep_moderate": ("Deep water, moderate", "#2a78d6"),
    "finite_steep": ("Finite depth, steep (new)", "#f2a272"),
    "deep_steep": ("Deep water, steep (new)", "#c4471b"),
}
MODEL, RETRAINED = "#eb6834", "#7a3fb0"
OLD_STEEPNESS_MAX = 0.15


def sample_stokes(arrays: Path, n: int) -> dict[str, np.ndarray]:
    """Carrier wavenumber, half-height a, k a, depth and group of n random Stokes rows (cached in DATA)."""
    cache = DATA / f"sample_{arrays.parent.name}.npz"
    if cache.exists():
        with np.load(cache) as saved:
            return dict(saved)
    rows = np.sort(np.random.default_rng(0).choice(STOKES_ROWS, n, replace=False))
    eta = np.load(arrays / "eta.npy", mmap_mode="r")[rows].astype(np.float64)
    spectrum = np.abs(np.fft.rfft(eta, axis=-1))
    carrier = spectrum[:, 1:].argmax(-1) + 1
    amplitude = (eta.max(-1) - eta.min(-1)) / 2
    sample = {"carrier": carrier, "amplitude": amplitude, "steepness": carrier * amplitude,
              "depth": np.load(arrays / "depth.npy", mmap_mode="r")[rows],
              "group": np.load(arrays / "parameter_group_id.npy", mmap_mode="r")[rows], "rows": rows}
    np.savez(cache, **sample)
    return sample


def save(fig: Figure, name: str) -> None:
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{suffix}", dpi=180)
    plt.close(fig)
    print(f"wrote {OUT / name}.png")


def steepness_figure(old: dict[str, np.ndarray], new: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.78, bottom=0.14, wspace=0.28)
    bins = np.geomspace(0.002, 0.35, 60)
    ax = axes[0]
    for sample, label, color, fill in ((old, "Old Stokes block", "#878d94", True), (new, "New Stokes block", MODEL, False)):
        weights = np.full(len(sample["steepness"]), 100 / len(sample["steepness"]))
        ax.hist(sample["steepness"], bins, weights=weights, histtype="stepfilled" if fill else "step",
                color=color, alpha=0.35 if fill else 1, lw=2, label=label)
        print(f"{label}: k a median {np.median(sample['steepness']):.3f}, 90th {np.percentile(sample['steepness'], 90):.3f}, "
              f"max {sample['steepness'].max():.3f}, share > 0.15 {100 * np.mean(sample['steepness'] > 0.15):.1f}%")
    ax.axvline(OLD_STEEPNESS_MAX, color="#59616a", lw=1, ls="--")
    ax.text(OLD_STEEPNESS_MAX * 1.12, 0.97, "old max\nk a = 0.15", transform=ax.get_xaxis_transform(), fontsize=8.5,
            color="#59616a", va="top")
    ax.set(xscale="log", xlabel="Initial steepness k a", ylabel="Share of Stokes states (%)")
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax.set_title("Steepness distribution", loc="left", fontsize=12)
    for ax, sample, title in ((axes[1], old, "Old: coverage"), (axes[2], new, "New: coverage")):
        for group in GROUPS:
            rows = sample["group"] == group
            if rows.any():
                jitter = np.random.default_rng(1).uniform(-0.3, 0.3, rows.sum())
                ax.scatter(sample["carrier"][rows] + jitter, sample["steepness"][rows], s=2, alpha=0.25, lw=0,
                           color=GROUPS[group][1], rasterized=True)
        ax.axhline(OLD_STEEPNESS_MAX, color="#59616a", lw=1, ls="--")
        ax.set(yscale="log", ylim=(0.002, 0.35), xlim=(1, 28), xlabel="Wavenumber k")
        ax.set_title(title, loc="left", fontsize=12)
    axes[1].set_ylabel("k a")
    handles = [Line2D([], [], marker="o", ls="none", color=color, label=label) for label, color in GROUPS.values()]
    axes[2].legend(handles=handles, loc="lower right", ncol=1, frameon=False, fontsize=8.5)
    fig.suptitle("Steep-Stokes dataset: steepness", x=0.06, y=0.97, ha="left", fontsize=14)
    fig.text(0.06, 0.885, "The low groups (k a < 0.03) are replaced by steep groups (0.15-0.25); the other families are "
             "unchanged. Amplitude ceilings: a <= 0.04 deep, a/h <= 0.2 finite depth.", fontsize=9.5, color="#59616a")
    save(fig, "14a-steep-stokes-steepness")


def examples_figure(new: dict[str, np.ndarray]) -> None:
    eta_all = np.load(NEW / "eta.npy", mmap_mode="r")
    gxi_all = np.load(NEW / "gxi.npy", mmap_mode="r")
    fig, axes = plt.subplots(2, 4, figsize=(15, 5.6), sharex=True)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.82, bottom=0.11, hspace=0.12, wspace=0.28)
    for column, group in enumerate(("deep_moderate", "finite_moderate", "deep_steep", "finite_steep")):
        rows = np.flatnonzero(new["group"] == group)
        pick = rows[np.argsort(new["steepness"][rows])[int(0.95 * len(rows))]]  # 95th percentile k a in the group
        k, a, depth = int(new["carrier"][pick]), new["amplitude"][pick], float(new["depth"][pick])
        eta, gxi = eta_all[new["rows"][pick]], gxi_all[new["rows"][pick]]
        start = int(np.argmax(eta[: 1024 // k]))  # align the first crest at phase 0
        span = np.arange(start, start + 2 * 1024 // k + 1) % 1024
        phase = np.arange(len(span)) * k / 1024
        mean = eta.mean()
        sine = mean + a * np.cos(2 * np.pi * phase)
        color = GROUPS[group][1]
        axes[0, column].plot(phase, sine, color="#b9bec4", lw=1.2, ls="--")
        axes[0, column].plot(phase, eta[span], color=color, lw=2)
        axes[1, column].plot(phase, gxi[span], color=color, lw=2)
        kh = f"kh = {k * depth:.2f}, a/h = {a / depth:.2f}" if group.startswith("finite") else f"kh = {k * depth:.0f}"
        axes[0, column].set_title(f"{GROUPS[group][0]}\nk = {k}, k a = {k * a:.3f}, {kh}", loc="left", fontsize=10)
        axes[1, column].set_xlabel("Wavelengths")
    axes[0, 0].set_ylabel("Surface eta")
    axes[1, 0].set_ylabel("G(eta) xi")
    for ax in axes.flat:
        ax.grid(lw=0.6)
    fig.suptitle("Steep-Stokes dataset: example states", x=0.06, y=0.975, ha="left", fontsize=14)
    fig.text(0.06, 0.925, "The 95th-percentile-steepness training state of each group. Dashed: a sine of the same "
             "height, for the sharper crests and flatter troughs of steep waves.", fontsize=9.5, color="#59616a")
    save(fig, "14b-steep-stokes-examples")


def audit_figure() -> None:
    with np.load(DATA / "truth_audit_frames.npz") as saved:
        eta, gxi, carrier, depth = saved["eta"], saved["gxi"], saved["carrier"], saved["depth"]
        selection, times = saved["selection"], saved["times"]
    power = np.abs(np.fft.rfft(eta, axis=-1)) ** 2
    high = power[..., 96:].sum(-1) / power[..., 1:].sum(-1)
    slope_sign = np.sign(np.roll(gxi, -1, axis=-1) - gxi)  # periodic, so every wavelength is counted
    extrema = (np.roll(slope_sign, -1, axis=-1) != slope_sign).sum(-1) / carrier
    worst = int(np.argmax(high[-1]))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1.2, 1, 1]})
    fig.subplots_adjust(left=0.06, right=0.98, top=0.74, bottom=0.14, wspace=0.3)
    ax = axes[0]
    k = carrier[worst]
    span = np.arange(2 * 1024 // k + 1)
    for frame, style, color, label in ((0, "-", "#222831", "t = 0"), (-1, "--", GROUPS["finite_steep"][1], "t = 200")):
        ax.plot(span * k / 1024, eta[frame, worst, span], style, color=color, lw=2, label=label)
    a = (eta[0, worst].max() - eta[0, worst].min()) / 2
    ax.set(xlabel="Wavelengths", ylabel="Surface eta")
    ax.set_title(f"Most high-k energy at T = 200: k = {k}, a/h = {a / depth[worst]:.2f}", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.grid(lw=0.6)
    colors = {"finite_steep, highest a/h": GROUPS["finite_steep"][1], "finite_steep, random": "#e8c9b4",
              "deep_steep, highest a": GROUPS["deep_steep"][1], "deep_moderate, highest a (k = 3-4)": GROUPS["deep_moderate"][1]}
    for name, color in colors.items():
        rows = selection == name
        axes[1].plot(times, np.maximum(high[:, rows], 1e-17), color=color, lw=0.8, alpha=0.6)
        axes[2].plot(times, extrema[:, rows], color=color, lw=0.8, alpha=0.6)
    axes[1].set(yscale="log", xlabel="Time t", ylabel="eta energy share at k >= 96")
    axes[1].set_title("High-k energy: harmonics settle by t = 20, no growth", loc="left", fontsize=11)
    axes[2].set(xlabel="Time t", ylabel="G(eta) xi extrema per wavelength", ylim=(0, 4))
    axes[2].set_title("No extra wiggles: 2 extrema per wavelength", loc="left", fontsize=11)
    for ax in axes[1:]:
        ax.grid(lw=0.6)
    handles = [Line2D([], [], color=color, lw=2, label=f"{name} ({(selection == name).sum()})")
               for name, color in colors.items()]
    axes[2].legend(handles=handles, loc="upper right", frameon=False, fontsize=8.5)
    fig.suptitle("Steep-Stokes dataset: M6 truth audit to T = 200", x=0.06, y=0.97, ha="left", fontsize=14)
    fig.text(0.06, 0.87, f"{len(selection)} riskiest generated states, FP64 M6 GL2 rollout, pad 8. All stay finite. "
             "The k >= 96 energy is the wave's own harmonics (multiples of k):\n"
             "states built without them develop them by t = 20 and then stay flat, with no grid-scale ringing.",
             fontsize=9.5, color="#59616a")
    save(fig, "14c-steep-stokes-truth-audit")
    print(f"audit: k>=96 share t0 max {high[0].max():.1e}, T200 max {high[-1].max():.1e}; "
          f"extrema per wavelength {extrema.min():.2f}-{extrema.max():.2f}")


def terminal_errors(trajs: Path) -> np.ndarray:
    with np.load(trajs) as saved:
        truth, pred = saved["truth_eta"][-1], saved["pred_eta"][-1]
    return 100 * np.linalg.norm(pred - truth, axis=-1) / np.linalg.norm(truth, axis=-1)


def baseline_figure(retrained: Path | None, retrained_label: str) -> None:
    old_errors = 100 * np.asarray(json.loads((ROOT / "outputs/hero_persistent_20261103/accuracy_T200/stokes.json")
                                             .read_text())["orders"]["hero"]["terminal_eta_errors"], dtype=float)
    old_groups = np.asarray(json.loads((ROOT / "outputs/c27_nested_b16_ema_low_lr_ep60_20261014/eval_epoch37_weight_ema/"
                                        "stokes_summary.json").read_text())["evaluation_source"]["selected_parameter_group_ids"])
    summary = json.loads((DATA / "hero_epoch37_new_split_stokes_summary.json").read_text())
    new_groups = np.asarray(summary["evaluation_source"]["selected_parameter_group_ids"])
    models = [("Hero (epoch 37)", MODEL, terminal_errors(DATA / "hero_epoch37_new_split_stokes_trajs.npz"))]
    if retrained is not None:
        models.append((retrained_label, RETRAINED, terminal_errors(retrained)))
    order = ("finite_low", "deep_low", "finite_moderate", "deep_moderate", "finite_steep", "deep_steep")
    fig, ax = plt.subplots(figsize=(13, 4.8))
    fig.subplots_adjust(left=0.08, right=0.98, top=0.8, bottom=0.1)
    rng = np.random.default_rng(0)
    width = 0.32
    for position, group in enumerate(order):
        entries = [("old split", "#878d94", old_errors[old_groups == group])] if group in old_groups else []
        entries += [(label, color, errors[new_groups == group]) for label, color, errors in models if group in new_groups]
        for slot, (label, color, values) in enumerate(entries):
            x = position + (slot - (len(entries) - 1) / 2) * width
            ax.scatter(x + rng.uniform(-0.07, 0.07, len(values)), values, s=22, color=color, alpha=0.75, lw=0, zorder=3)
            median = np.median(values)
            ax.plot([x - 0.12, x + 0.12], [median, median], color="#222831", lw=2, zorder=4)
            left, middle = len(entries) > 1 and slot == 0, 0 < slot < len(entries) - 1  # labels clear neighbours
            ax.annotate(f"{median:.2g}%", (x, median) if middle else (x - 0.13 if left else x + 0.13, median),
                        xytext=(0, 9) if middle else (0, 0), textcoords="offset points", fontsize=8,
                        va="bottom" if middle else "center", ha="center" if middle else "right" if left else "left",
                        color="#222831")
    ax.set_xticks(range(len(order)), [GROUPS[group][0] for group in order], fontsize=9)
    ax.set(yscale="log", ylabel="Terminal surface error at T = 200 (%)")
    ax.grid(axis="y", lw=0.6)
    ax.axvspan(3.5, 5.5, color="#f3f1ec", zorder=0)
    handles = [Line2D([], [], marker="o", ls="none", color="#878d94", label="Hero (epoch 37), old test split"),
               *[Line2D([], [], marker="o", ls="none", color=color, label=f"{label}, new test split")
                 for label, color, _ in models]]
    ax.legend(handles=handles, frameon=False, loc="upper left", fontsize=9)
    pooled = {label: np.median(errors) for label, _, errors in models}
    fig.suptitle("Steep-Stokes test split: neural model error by group", x=0.08, y=0.97, ha="left", fontsize=14)
    fig.text(0.08, 0.875, f"32 stratified test states per split, T = 200, bars at medians. Median over all 32: old split "
             f"{np.median(old_errors):.2g}%; new split " + ", ".join(f"{k} {v:.2g}%" for k, v in pooled.items()) + ".",
             fontsize=9.5, color="#59616a")
    save(fig, "14d-steep-stokes-model-error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=40_000)
    parser.add_argument("--retrained", type=Path, help="stokes_trajs.npz of a model on the new split, for 14d.")
    parser.add_argument("--retrained-label", default="Retrained")
    args = parser.parse_args()
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#c6cbd0", "grid.color": "#edf0f2",
        "xtick.color": "#59616a", "ytick.color": "#59616a",
    })
    old, new = sample_stokes(OLD, args.sample), sample_stokes(NEW, args.sample)
    steepness_figure(old, new)
    examples_figure(new)
    audit_figure()
    baseline_figure(args.retrained, args.retrained_label)
