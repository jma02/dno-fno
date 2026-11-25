"""CARBS over the one-epoch kernel-dataset screens: one suggestion in flight per GPU.

Every finished Muon screen on the kernel dataset (outputs/c27_nested_b16_*, seed 0) is an observation, so hand-run
screens seed the search and a restarted driver picks up where it left off. Each suggestion runs through
scripts/one_epoch_screen.sh as tag carbs_NNN; its cost is its training time as if alone on the GPU (Driver.idle_cost).
Objective (minimized): log JONSWAP geomean/M3 plus log-excess of Stokes and BF over 1x M3 and Tanaka over 2x M3.
Usage: uv run --no-sync python scripts/carbs_screens.py --gpus 0 1 --wait_pids PID0 PID1
"""

import argparse
import json
import math
import re
import subprocess
import threading
import time
from pathlib import Path

from carbs import CARBS, CARBSParams, LinearSpace, LogSpace, ObservationInParam, Param

ROOT = Path(__file__).resolve().parents[1]
DATASET = "outputs/twoway_x2_dataset_20261124/arrays"
SCORES = ROOT / "outputs/jonswap_slope_panel_20261114/one_epoch_scores.log"
LIMITS = {"stokes": 1.0, "benjamin_feir": 1.0, "tanaka": 2.0}
SPACE = [
    Param("batch_size", LogSpace(min=48, max=256, is_integer=True, rounding_factor=16), 64),
    Param("lr", LogSpace(min=1e-4, max=2e-3), 3.5e-4),
    Param("muon_lr", LogSpace(min=3e-4, max=3e-3), 5.1e-4),
    Param("counter_propagating_weight", LogSpace(min=1, max=15), 5.8),
    Param("gradient_ema_decay", LinearSpace(min=0, max=0.9), 0.05),
    Param("mode_balanced_weight", LogSpace(min=1, max=20), 5.2),
    Param("hadamard_weight", LogSpace(min=0.01, max=0.16), 0.047),
    Param("translation_tangent_weight", LogSpace(min=2, max=40), 4.9),
    Param("phase_mechanism_weight", LogSpace(min=5e-4, max=1.3e-2), 1.4e-3),
    Param("rollout_training_weight", LogSpace(min=0.2, max=2), 0.68),
    Param("cs_mult_hidden", LogSpace(min=80, max=320, is_integer=True, rounding_factor=16), 112),
    Param("weight_ema_decay", LinearSpace(min=0.99, max=0.999), 0.995),
    Param("weight_ema_start_fraction", LinearSpace(min=0.5, max=0.95), 0.8),
    Param("rollout_training_steps", LogSpace(min=5, max=30, is_integer=True), 10),
]
PROGRESS = re.compile(r"Train 001:[^\n]*?\| (\d+)/\d+ \[([\d:]+)<")
LINE = re.compile(r"\S+ \S+ (\S+) epoch 1 (\w+): finite (\d+)/32, .*geomean/M3 ([\d.]+)")


def scores() -> tuple[dict[str, dict[str, tuple[int, float]]], set[str]]:
    """Per tag: family -> (finite count, geomean/M3) from the last epoch-1 lines; plus the set of finished tags."""
    text = SCORES.read_text()
    table: dict[str, dict[str, tuple[int, float]]] = {}
    for tag, family, finite, geomean in LINE.findall(text):
        table.setdefault(tag, {})[family] = (int(finite), float(geomean))
    return table, set(re.findall(r"\S+ \S+ (\S+) training process gone", text))


def objective(row: dict[str, tuple[int, float]]) -> tuple[float, bool]:
    if len(row) < 4 or any(finite < 32 for finite, _ in row.values()):
        return 10.0, True
    return math.log(row["jonswap_tma"][1]) + sum(max(0.0, math.log(row[f][1] / lim)) for f, lim in LIMITS.items()), False


class Driver:
    def __init__(self) -> None:
        self.carbs = CARBS(CARBSParams(better_direction_sign=-1, seed=int(time.time()), num_random_samples=1,
                                       is_wandb_logging_enabled=False, is_saved_on_every_observation=False,
                                       resample_frequency=0, max_suggestion_cost=6000), SPACE)
        self.lock = threading.Lock()
        self.seen: set[str] = set()
        self.idle_rates: list[float] = []

    def idle_cost(self, tag: str) -> float:
        """Training seconds the run would have taken alone on its GPU: runtime x (mean rate / idle rate).

        The idle rate is the 90th percentile of the run's 5-minute training throughput; a run shared for its whole
        epoch (below 70% of the median idle rate so far) is charged at that median instead.
        """
        run = ROOT / f"outputs/c27_nested_b16_{tag}"
        runtime = json.loads((run / "summary.json").read_text())["runtime_seconds"]
        samples = [(sum(int(x) * 60 ** i for i, x in enumerate(reversed(clock.split(":")))), int(steps))
                   for steps, clock in PROGRESS.findall((run / "launch.log").read_text().replace("\r", "\n"))]
        rates, j = [], 0
        for t, n in samples:
            while j < len(samples) and samples[j][0] - t < 300:
                j += 1
            if j == len(samples):
                break
            rates.append((samples[j][1] - n) / (samples[j][0] - t))
        idle = sorted(rates)[int(0.9 * (len(rates) - 1))]
        reference = sorted(self.idle_rates)[len(self.idle_rates) // 2] if self.idle_rates else idle
        if idle >= 0.7 * reference:
            self.idle_rates.append(idle)
        else:
            idle = reference
        return runtime * samples[-1][1] / samples[-1][0] / idle

    def observe(self, tag: str, inputs: dict, row: dict[str, tuple[int, float]], cost: float) -> None:
        output, failed = objective(row)
        self.carbs.observe(ObservationInParam(input=inputs, output=output, cost=cost, is_failure=failed))
        self.seen.add(tag)
        print(f"{time.strftime('%H:%M')} observed {tag}: objective {output:.3f} cost {cost / 60:.0f} min", flush=True)

    def ingest(self) -> None:
        """Observe finished screens not yet seen whose recipe lies in the search space."""
        table, done = scores()
        for tag in sorted(done - self.seen):
            config_path = ROOT / f"outputs/c27_nested_b16_{tag}/config.json"
            if tag not in table or not config_path.exists():
                continue
            config = json.loads(config_path.read_text())
            inputs = {p.name: config.get(p.name, 0.0) for p in SPACE}
            if (config["dataset"] == DATASET and config["seed"] == 0 and config.get("hadamard_flow_fraction", 0) == 0
                    and (config["width"], config["latent"]) == (320, 4)
                    and all(p.space.min <= inputs[p.name] <= p.space.max for p in SPACE)):
                self.observe(tag, inputs, table[tag], self.idle_cost(tag))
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
            start = time.time()
            subprocess.run([ROOT / "scripts/one_epoch_screen.sh", DATASET, tag, str(gpu), *flags], check=False)
            with self.lock:
                table, _ = scores()
                summary = ROOT / f"outputs/c27_nested_b16_{tag}/summary.json"
                self.observe(tag, suggestion, table.get(tag, {}),
                             self.idle_cost(tag) if summary.exists() else time.time() - start)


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
