"""Fresh one-epoch CARBS screens centered on the full-band s004 NorMuon recipe.

Trial zero measures the center. Only this search's validation rollouts enter CARBS.
Minimize mean log error relative to M3 on Tanaka and JONSWAP/TMA at T=200;
also report the separate Tanaka and shallow JONSWAP 64-case validation panels.

    uv run --no-sync python scripts/carbs_screens.py --gpus 0 1 --trials 12 \
        --ready-file outputs/ablate_e10_cutoff/ready
"""

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from carbs import CARBS, CARBSParams, LinearSpace, LogSpace, ObservationInParam, Param, ParamDictType

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
CENTER = json.loads((OUTPUTS / "c27_nested_b16_s004_c45_had0_normuon_fb_d384_e10_f32/config.json").read_text())
STEPS = math.ceil(CENTER["train_examples"] / CENTER["batch_size"])
PANELS = {
    "tuning": (OUTPUTS / "tuning_panel_s004_32_T200", ("stokes", "tanaka", "benjamin_feir", "jonswap_tma")),
    "tanaka64": (OUTPUTS / "tanaka_panel_s004_64_T200", ("tanaka",)),
    "shallow64": (OUTPUTS / "shallow_panel_s004_64_T200", ("jonswap_tma",)),
}
LIMITS = {"stokes": 1.0, "benjamin_feir": 1.0, "one_way": 1.0}
FIXED = ("width", "latent", "cs_mult_hidden", "cs_mult_layers", "cs_context_hidden", "batch_size",
         "hadamard_weight", "label_k_max", "data_k_max", "data_high_band_weight")
RANGES = {
    "lr": LogSpace(min=1e-4, max=2e-3),
    "muon_lr": LogSpace(min=3e-4, max=3e-3),
    "counter_propagating_weight": LogSpace(min=1, max=40),
    "gradient_ema_decay": LinearSpace(min=0, max=0.9),
    "mode_balanced_weight": LogSpace(min=1, max=40),
    "translation_tangent_weight": LogSpace(min=0.1, max=40),
    "phase_mechanism_weight": LogSpace(min=5e-4, max=1.3e-2),
    "rollout_training_weight": LogSpace(min=0.2, max=5),
    "weight_ema_decay": LinearSpace(min=0.99, max=0.999),
    "weight_ema_start_fraction": LinearSpace(min=0.5, max=0.95),
    "rollout_training_steps": LogSpace(min=5, max=30, is_integer=True),
}
SPACE = [Param(name, bounds, CENTER[name]) for name, bounds in RANGES.items()]


def errors(path: Path, order: str) -> np.ndarray:
    return np.asarray(json.loads(path.read_text())["orders"][order]["terminal_eta_errors"], dtype=float)


def screen(run: Path, gpu: int, inputs: ParamDictType, *extra_flags: str) -> dict[str, float]:
    # train_paper.sh auto-resumes by run name. Reserve a new, empty directory instead.
    run.mkdir(parents=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), XLA_PYTHON_CLIENT_MEM_FRACTION="0.40",
               XLA_PYTHON_CLIENT_PREALLOCATE="false", DATASET=CENTER["dataset"], OUTPUT_ROOT=str(run.parent),
               RUN_NAME=run.name, STOP_AFTER_EPOCH="1")
    flags = [f"--{name}={inputs[name]}" for name in RANGES] + list(extra_flags)
    print(f"{time.strftime('%F %H:%M')} GPU {gpu} start {run.name} {' '.join(flags)}", flush=True)
    subprocess.run([ROOT / "scripts/train_paper.sh", "--epochs=1", "--schedule_epochs=1", "--early_stopping_patience=0",
                    "--cs_mult_residual", "--cs_fused_multiplier", "--normuon",
                    *(f"--{name}={CENTER[name]}" for name in FIXED), *flags], env=env, cwd=ROOT, check=True)

    # Score the just-completed weight EMA directly; no shared score log or checkpoint copies.
    row = {}
    with (run / "validation.log").open("w") as log:
        for key, (panel, families) in PANELS.items():
            print(f"{time.strftime('%F %H:%M')} GPU {gpu} {run.name} scoring {key}", flush=True)
            subprocess.run([sys.executable, ROOT / "scripts/eval_classical_panel.py", "--orders", "--hero-nnet", "64",
                            "--families", *families, "--reference", panel, "--output", run / key,
                            "--hero-run", run, "--hero-checkpoint-dir", run / "latest_ckpt"],
                           env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            for family in families:
                filename = f"{family}.json"
                ratios = errors(run / key / filename, "hero") / errors(panel / "classical" / filename, "3")
                row[family if key == "tuning" else key] = float(np.exp(np.mean(np.log(ratios))))
                if key == "tuning" and family == "jonswap_tma":
                    source = json.loads((panel / "jonswap_tma_summary.json").read_text())["evaluation_source"]
                    two = np.array(["__right_0p5" in g for g in source["selected_parameter_group_ids"]])
                    row["two_way"] = float(np.exp(np.mean(np.log(ratios[two]))))
                    row["one_way"] = float(np.exp(np.mean(np.log(ratios[~two]))))
    return row


class Driver:
    def __init__(self, output: Path, trials: int) -> None:
        self.carbs = CARBS(CARBSParams(better_direction_sign=-1, seed=20261213,
                                       is_wandb_logging_enabled=False, is_saved_on_every_observation=False,
                                       resample_frequency=0, max_suggestion_cost=CENTER["train_examples"] // 40), SPACE)
        self.output = output
        self.trials = iter(range(trials))
        self.lock = threading.Lock()

    def worker(self, gpu: int) -> None:
        while True:
            with self.lock:
                i = next(self.trials, None)
                if i is None:
                    return
                inputs: ParamDictType = (self.carbs.suggest().suggestion if i
                                         else {p.name: p.search_center for p in SPACE})
            run = self.output / f"trial_{i:03d}"
            try:
                row = screen(run, gpu, inputs)
            except subprocess.CalledProcessError as exc:
                print(f"{run.name}: {exc}", flush=True)
                row = {}
            failed = (not row or not all(math.isfinite(x) and x > 0 for x in row.values())
                      or any(row[f] > lim for f, lim in LIMITS.items()))
            output = 10.0 if failed else (math.log(row["tanaka"]) + math.log(row["jonswap_tma"])) / 2
            with self.lock:
                self.carbs.observe(ObservationInParam(input=inputs, output=output, cost=STEPS, is_failure=failed))
                print(f"{time.strftime('%F %H:%M')} GPU {gpu} {run.name} geomeans/M3 {row} "
                      f"objective {output:.6f}{' (failed)' if failed else ''}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--ready-file", type=Path, required=True, help="Wait for this file before starting either worker.")
    parser.add_argument("--output", type=Path, default=OUTPUTS / "carbs_fb384")
    parser.add_argument("--trials", type=int, required=True, help="Total screens across the GPUs, including the center.")
    args = parser.parse_args()
    print(f"{time.strftime('%F %H:%M')} {args.trials} screens on GPUs {args.gpus}, waiting for {args.ready_file}", flush=True)
    while not args.ready_file.is_file():
        time.sleep(10)
    print(f"{time.strftime('%F %H:%M')} ready; starting fresh search in {args.output}", flush=True)
    driver = Driver(args.output.resolve(), args.trials)
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(driver.worker, args.gpus))


if __name__ == "__main__":
    main()
