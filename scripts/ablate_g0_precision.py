"""One independent fb384 screen against CARBS trial 000. Queue with bash scripts/queue_g0_precision.sh."""
import json
import os
import subprocess
import sys
import time

import numpy as np

from carbs_screens import OUTPUTS, PANELS, ROOT, errors, screen
from score_pointwise_test import score_pointwise
from scripts.classical_optimized import HERO
from solver.gen_data.pipeline.types import DatasetSplit, PhysicalFamilyId

OUT = OUTPUTS / "fb384_g0_precision"
CONTROL = OUTPUTS / "carbs_fb384/trial_000"
ARM = OUT / "fp64"
RUNS = {"fp32": CONTROL, "fp64": ARM}
METHOD = HERO + "_spectral_all_boundaries_stages_carry_local"


def paired(name: str, a: np.ndarray, b: np.ndarray, m3: np.ndarray) -> str:
    valid_a, valid_b = np.isfinite(a), np.isfinite(b)
    both = valid_a & valid_b & np.isfinite(m3)
    prefix = f"| {name} | {len(a)} | {valid_a.sum()} / {valid_b.sum()} | {both.sum()} |"
    if not both.any():
        return prefix + " - | - | - | - | - | - |"
    a, b, m3 = a[both], b[both], m3[both]
    mean = f"{a.mean():.6g} / {b.mean():.6g}"
    median = f"{np.median(a):.6g} / {np.median(b):.6g}"
    p95 = f"{np.quantile(a, .95):.6g} / {np.quantile(b, .95):.6g}"
    ratios = np.exp(np.log(np.stack((a, b)) / m3).mean(axis=1))
    return (f"{prefix} {mean} | {median} | {p95} | {ratios[0]:.5g} / {ratios[1]:.5g} | "
            f"{ratios[1] / ratios[0]:.5g} | {(b < a).sum()} |")


if __name__ == "__main__":
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    # Only the hyperparameters come from the control; screen creates a new run and never calls CARBS.observe.
    screen(ARM, gpu, json.loads((CONTROL / "config.json").read_text()), "--cs_g0_fp64")

    # Time both before opening a JAX context here, so the benchmark has the device to itself.
    uuid = subprocess.check_output(["nvidia-smi", "-i", str(gpu), "--query-gpu=uuid", "--format=csv,noheader"],
                                   text=True).strip()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid,
               XLA_FLAGS="--xla_gpu_experimental_stream_annotation=true --xla_gpu_autotune_level=0")
    for name, run in RUNS.items():
        command = [sys.executable, ROOT / "scripts/time_single_rollouts.py", "--families", "tanaka",
                   "--trajectories", PANELS["tuning"][0], "--methods", METHOD, "--reference", "cached_M6",
                   "--candidate-run", run, "--checkpoint", "best_weight_ema", "--checkpoint-dir", run / "latest_ckpt",
                   "--classical-backend", "optimized", "--hero-nnet", "64", "--pad-factor", "1", "--graph-fft",
                   "--unroll-stages", "--bernoulli-fft", "cufftdx_both", "--materialize-spectra", "--pack-saved-inputs",
                   "--require-idle-gpu", "--repeats", "3", "--output", OUT / f"timing_{name}.json"]
        while (result := subprocess.run(command, cwd=ROOT, env=env)).returncode == 75:
            time.sleep(30)
        result.check_returncode()

    for name, run in RUNS.items():
        print(f"Pointwise validation: {name}", flush=True)
        score_pointwise(run, DatasetSplit.VALIDATION, OUT / f"pointwise_{name}")

    header = ("| Family | N | Finite | Paired | Mean | Median | p95 | Geomean / M3 | FP64 / FP32 | FP64 wins |\n"
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines = ["# Standalone G0 precision, fb384 epoch 1 EMA", "",
             "Pairs are FP32 control / FP64 G0. Errors are relative L2 on matched finite cases. "
             "Ratios are geometric means of per-case ratios; smaller is better.", "",
             "## Surface elevation at T=200", "", header]
    for key, (panel, families) in PANELS.items():
        for family in families:
            path = f"{family}.json"
            lines.append(paired(f"{key}: {family}", errors(CONTROL / key / path, "hero"),
                                errors(ARM / key / path, "hero"), errors(panel / "classical" / path, "3")))

    with np.load(OUT / "pointwise_fp32/paired.npz") as control, np.load(OUT / "pointwise_fp64/paired.npz") as arm:
        np.testing.assert_array_equal(control["rows"], arm["rows"])
        families = control["family"]
        m3 = control["m3"]
        for metric, title in (("training", "native forward"), ("learned", "shared FP64 G0 + G1")):
            lines.extend(["", f"## Pointwise DNO, k=0..384, {title}", "", header])
            a, b = control[metric], arm[metric]
            for group in PhysicalFamilyId:
                mask = families == group
                lines.append(paired(group.name.lower(), a[mask], b[mask], m3[mask]))
            lines.append(paired("All validation snapshots", a, b, m3))

    lines.extend(["", "## Cost", "", "Epoch wall time includes setup and validation; GPU sharing can differ. "
                  "Rollout latency is the median of three warm batch-one runs on the same Tanaka validation case.",
                  "", "| G0 | Epoch wall (s) | T=200 rollout (s) |", "| --- | ---: | ---: |"])
    for name, run in RUNS.items():
        wall = json.loads((run / "summary.json").read_text())["runtime_seconds"]
        timing = json.loads((OUT / f"timing_{name}.json").read_text())
        seconds = timing["families"]["tanaka"]["methods"][METHOD]["seconds"]
        lines.append(f"| {name} | {wall:.2f} | {np.median(seconds):.6f} |")
    report = "\n".join(lines) + "\n"
    (OUT / "comparison.md").write_text(report)
    print(report)
