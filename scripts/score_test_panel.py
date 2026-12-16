"""Score one family with the paper's epoch-10 EMA and M1–M5, then bootstrap whole waves."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL = "s004_c45_had0_normuon_fb_d384_e10_f32"
FAMILIES = {"stokes": "Stokes", "tanaka": "Tanaka", "benjamin_feir": "Benjamin–Feir", "jonswap_tma": "JONSWAP/TMA"}


def interval(estimate: float, samples: np.ndarray) -> str:
    lo, hi = np.quantile(samples, (0.025, 0.975))
    return f"{estimate:.4g} [{lo:.4g}, {hi:.4g}]"


def summarize(panel: Path, family: str, ema_run: Path | None = None) -> str:
    output = ema_run / panel.name if ema_run else panel
    model = "ema" if ema_run else MODEL
    with np.load(output / f"{family}_histories.npz") as saved:
        data = dict(saved)
    baseline = data[f"{family}_3"][-1]
    valid_m3 = (data[f"{family}_3_valid"] & np.isfinite(baseline) & (baseline > 0)
                & np.isfinite(data[f"{family}_3_energy"][-1]))
    lines = [
        f"# {FAMILIES[family]} at T = {data['times'][-1]:g}",
        "",
        "Surface errors are relative L² errors against M6. Drift is the absolute relative change in the M6 Hamiltonian.",
        "The ×M3 column gives the geometric mean of within-wave error ratios. Smaller is better.",
        "Brackets show 95% percentile intervals from 10,000 bootstrap samples of the selected waves.",
        "Each sample keeps both methods on the same waves. These intervals describe case variation for one trained model.",
        "",
        "| Method | Valid | Median surface error | Mean drift | Paired with M3 | ×M3 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method in (model, 1, 2, 3, 4, 5):
        key = f"{family}_{method}"
        errors = data[key][-1]
        drift = abs(data[f"{key}_energy"][-1])
        valid = data[f"{key}_valid"] & np.isfinite(errors) & np.isfinite(drift)
        paired = valid & valid_m3
        median = energy = ratio = "—"
        if valid.any():
            indices = np.random.default_rng(20261213).choice(np.flatnonzero(valid), (10_000, valid.sum()))
            median = interval(float(np.median(errors[valid])), np.median(errors[indices], axis=1))
            energy = interval(float(drift[valid].mean()), drift[indices].mean(axis=1))
        if paired.any():
            indices = np.random.default_rng(20261213).choice(np.flatnonzero(paired), (10_000, paired.sum()))
            with np.errstate(divide="ignore", invalid="ignore"):
                log_ratio = np.log(errors / baseline)
            ratio = interval(float(np.exp(log_ratio[paired].mean())), np.exp(log_ratio[indices].mean(axis=1)))
        label = ("EMA" if ema_run else "Epoch 10 EMA") if method == model else f"M{method}"
        lines.append(f"| {label} | {valid.sum()}/{valid.size} | {median} | {energy} | {paired.sum()} | {ratio} |")
    lines += ["", "A valid run stays finite with positive water depth at every saved time and has finite terminal metrics.",
              "The paired comparison additionally requires a valid M3 run with positive terminal error."]
    if family == "stokes":
        key = f"{family}_{model}"
        history = np.abs(data[f"{key}_energy"])
        keep = data[f"{key}_valid"] & np.isfinite(data[key][-1]) & np.isfinite(history).all(axis=0)
        if keep.any():
            t0, t1, t2 = data["times"][-3:]
            history = history[:, keep]
            left, middle, right = history[-3:]
            excess = middle - (left + right) / 2
            draws = np.random.default_rng(20261213).choice(excess, (10_000, len(excess)))
            largest = np.argmax(abs(excess))
            with np.load(panel / "stokes_trajs.npz") as waves:
                ids = waves["simulation_ids"][keep]
            lines += ["", "## Stokes drift near the final time", "",
                      f"At t = {t0:g}, {t1:g} and {t2:g}, the mean drift (n = {len(excess)}) was "
                      f"{left.mean():.4g}, {middle.mean():.4g} and {right.mean():.4g}, respectively.",
                      f"At t = {t1:g} the difference from the average of the neighboring frames was "
                      f"{interval(float(excess.mean()), draws.mean(axis=1))}. "
                      f"Wave {ids[largest]} made the largest absolute contribution "
                      f"({excess[largest] / len(excess):+.4g} in the mean)."]
            peak = history.mean(axis=1).argmax()
            lines += ["", f"Median terminal drift was {np.median(right):.4g}. "
                      "The following contributions use the same waves throughout.",
                      "", "| Quantity | Mean | Largest absolute contributions to the mean by wave |",
                      "| --- | ---: | --- |"]
            for label, values in ((f"Peak at t = {data['times'][peak]:g}", history[peak]),
                                  (f"Level at t = {t2:g}", right),
                                  (f"Change from t = {t1:g} to {t2:g}", right - middle)):
                top = np.argsort(abs(values))[::-1][:2]
                contributions = ", ".join(f"{ids[i]} ({values[i] / len(ids):+.4g})" for i in top)
                lines.append(f"| {label} | {values.mean():.4g} | {contributions} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--family", choices=FAMILIES, required=True)
    parser.add_argument("--ema-run", type=Path, help="Score an exported EMA into RUN/<reference panel name>.")
    args = parser.parse_args()
    output = args.ema_run / args.reference.name if args.ema_run else args.reference
    subprocess.run([sys.executable, str(ROOT / "final-paper-plots/error_vs_time.py"),
                    "--gpu", os.environ["CUDA_VISIBLE_DEVICES"], "--reference", str(args.reference),
                    "--score-family", args.family,
                    *(["--ema-run", str(args.ema_run)] if args.ema_run else [])], check=True)
    report = summarize(args.reference, args.family, args.ema_run)
    (output / f"{args.family}_scores.md").write_text(report)
    print(report)
