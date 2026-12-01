"""CARBS over one-epoch screens of the residual-multiplier model on the x2 dataset: one suggestion in flight per GPU.

Screens are scored on the tuning panel (outputs/tuning_panel_x2_32_T200: 32 x2 validation-split cases per family,
JONSWAP's in proportion to its parameter groups), never on the test panel. Every residual-multiplier screen on the x2
dataset (outputs/c27_nested_b16_*, seed 0) with a tuning-panel score is an observation, so hand-run screens seed the
search and a restarted driver picks up where it left off. Each suggestion runs through scripts/one_epoch_screen.sh as
tag carbs_NNN; its cost is its training steps per epoch, so another user's job sharing the GPU cannot change it.
Objective (minimized): log two-way JONSWAP geomean/M3. A screen with Stokes, BF or one-way JONSWAP over 1x M3, or
Tanaka over 2x M3, counts as failed: CARBS keeps failures off its Pareto front and steers away from them.
Usage: uv run --no-sync python scripts/carbs_screens.py --gpus 0 1 --wait_pids PID0 PID1
"""

import argparse
import json
import math
import os
import re
import subprocess
import threading
import time
from contextlib import suppress
from pathlib import Path

from carbs import CARBS, CARBSParams, LinearSpace, LogSpace, ObservationInParam, Param

ROOT = Path(__file__).resolve().parents[1]
DATASET = "outputs/twoway_x2_dataset_20261124/arrays"
TRAIN_ROWS = 16_513_720
SCORES = ROOT / "outputs/tuning_panel_x2_32_T200/one_epoch_scores.log"
LIMITS = {"stokes": 1.0, "benjamin_feir": 1.0, "one_way": 1.0, "tanaka": 2.0}
SPACE = [  # centred on carbs_045 (7-layer residual multiplier, batch 48); loss-weight bounds widened where it sat near one
    Param("batch_size", LogSpace(min=48, max=256, is_integer=True, rounding_factor=16), 48),
    Param("lr", LogSpace(min=1e-4, max=2e-3), 4.89e-4),
    Param("muon_lr", LogSpace(min=3e-4, max=3e-3), 9.86e-4),
    Param("counter_propagating_weight", LogSpace(min=1, max=40), 9.59),
    Param("gradient_ema_decay", LinearSpace(min=0, max=0.9), 0.0824),
    Param("mode_balanced_weight", LogSpace(min=1, max=40), 12.4),
    Param("hadamard_weight", LogSpace(min=0.01, max=0.4), 0.1),
    Param("translation_tangent_weight", LogSpace(min=0.1, max=40), 1.13),
    Param("phase_mechanism_weight", LogSpace(min=5e-4, max=1.3e-2), 2.76e-3),
    Param("rollout_training_weight", LogSpace(min=0.2, max=5), 1.62),
    # Symbol (depth) networks: evaluated once per simulation, so width only costs training time, but 640 wide trains
    # 2.5x slower than 320 (x2_c45_depth640: ~19 h per epoch), longer than a trial can take.
    Param("cs_mult_hidden", LogSpace(min=80, max=320, is_integer=True, rounding_factor=16), 320),
    Param("weight_ema_decay", LinearSpace(min=0.99, max=0.999), 0.993),
    Param("weight_ema_start_fraction", LinearSpace(min=0.5, max=0.95), 0.887),
    Param("rollout_training_steps", LogSpace(min=5, max=30, is_integer=True), 10),
    Param("cs_mult_layers", LinearSpace(min=2, max=8, is_integer=True), 7),
    Param("cs_context_hidden", LogSpace(min=8, max=64, is_integer=True, rounding_factor=8), 56),
    # Trunk shape: width capped at the shipped kernel's 320; latent 5-6 add branches and must be timed before they ship.
    Param("width", LinearSpace(min=192, max=320, is_integer=True, rounding_factor=32), 256),
    Param("latent", LinearSpace(min=3, max=6, is_integer=True), 4),
]
LINE = re.compile(r"\S+ \S+ (\S+) epoch 1 (\w+): finite (\d+)/(\d+), .*?geomean/M3 ([\d.]+)"
                  r"(?:; two-way ([\d.]+) beats \S+; one-way ([\d.]+))?")


def scores() -> tuple[dict[str, dict[str, float]], set[str]]:
    """Per tag: geomean/M3 per family and JONSWAP's two_way and one_way from the last epoch-1 lines, NaN for a family
    with a blown-up case; plus the set of finished tags."""
    text = ""
    with suppress(FileNotFoundError):  # no screen scored on the tuning panel yet
        text = SCORES.read_text()
    table: dict[str, dict[str, float]] = {}
    for tag, family, finite, total, geomean, two_way, one_way in LINE.findall(text):
        row = table.setdefault(tag, {})
        row[family] = float(geomean) if finite == total else math.nan
        if two_way:
            row |= {"two_way": float(two_way), "one_way": float(one_way)}
    return table, set(re.findall(r"\S+ \S+ (\S+) training process gone", text))


def objective(row: dict[str, float]) -> tuple[float, bool]:
    if len(row) < 6 or any(map(math.isnan, row.values())) or any(row[f] > lim for f, lim in LIMITS.items()):
        return 10.0, True
    return math.log(row["two_way"]), False


class Driver:
    def __init__(self) -> None:
        self.carbs = CARBS(CARBSParams(better_direction_sign=-1, seed=int(time.time()), num_random_samples=1,
                                       is_wandb_logging_enabled=False, is_saved_on_every_observation=False,
                                       resample_frequency=0, max_suggestion_cost=TRAIN_ROWS // 40), SPACE)
        self.lock = threading.Lock()
        self.seen: set[str] = set()

    def observe(self, tag: str, inputs: dict, row: dict[str, float]) -> None:
        output, failed = objective(row)
        cost = TRAIN_ROWS // inputs["batch_size"]
        self.carbs.observe(ObservationInParam(input=inputs, output=output, cost=cost, is_failure=failed))
        self.seen.add(tag)
        print(f"{time.strftime('%H:%M')} observed {tag}: objective {output:.3f}{' (failed)' if failed else ''} "
              f"cost {cost} steps", flush=True)

    def ingest(self) -> None:
        """Observe finished screens not yet seen whose recipe lies in the search space."""
        table, done = scores()
        for tag in sorted(done - self.seen):
            config_path = ROOT / f"outputs/c27_nested_b16_{tag}/config.json"
            if tag not in table or not config_path.exists():
                continue
            config = json.loads(config_path.read_text())
            config = {"cs_mult_layers": 1, "cs_context_hidden": config["cs_surface_context_width"], **config}
            inputs = {p.name: config.get(p.name, 0.0) for p in SPACE}
            if (config["dataset"] == DATASET and config["seed"] == 0 and config.get("hadamard_flow_fraction", 0) == 0
                    and config.get("shallow_weight", 1.0) == 1.0 and not config.get("cs_mult_scaled_inputs", False)
                    and not config.get("cs_mult_depth_film", False)
                    and config.get("cs_mult_residual", False)
                    and all(p.space.min <= inputs[p.name] <= p.space.max for p in SPACE)):
                self.observe(tag, inputs, table[tag])
            self.seen.add(tag)

    def worker(self, gpu: int, wait_pid: int) -> None:
        while Path(f"/proc/{wait_pid}").exists():
            time.sleep(30)
        while True:
            with self.lock:
                self.ingest()
                suggestion = self.carbs.suggest().suggestion
                tag = f"carbs_{len(list(ROOT.glob('outputs/c27_nested_b16_carbs_*'))):03d}"
                (ROOT / f"outputs/c27_nested_b16_{tag}").mkdir()
            flags = [f"--{p.name}={suggestion[p.name]:.4g}" for p in SPACE]
            print(f"{time.strftime('%H:%M')} GPU {gpu} start {tag} {' '.join(flags)}", flush=True)
            # Reshaped trunks only run on the JAX path; it matched the kernel on x2_c36_ml6res (JONSWAP 0.728 vs 0.724).
            subprocess.run([ROOT / "scripts/one_epoch_screen.sh", DATASET, tag, str(gpu), *flags, "--cs_mult_residual"],
                           check=False, env={**os.environ, "SCORER": "scripts/eval_jax_panel.py"})
            with self.lock:
                table, _ = scores()
                self.observe(tag, suggestion, table.get(tag, {}))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--wait_pids", type=int, nargs="+", default=[0, 0], help="Start each GPU once this PID exits.")
    args = parser.parse_args()
    driver = Driver()
    with driver.lock:
        driver.ingest()
    threads = [threading.Thread(target=driver.worker, args=g) for g in zip(args.gpus, args.wait_pids)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


if __name__ == "__main__":
    main()
