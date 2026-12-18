"""Recover nonfinite times from the last saved CS state before a failed check.

Run with JAX_PLATFORMS=cpu and python -m scripts.replay_finite_times PANEL.
Use --dry-m1 on the continuation GPU to replay M1 depth failures beyond T=1000.
The compact archives combined nonfinite and dry states into a single mask.
Record both events separately on replay, preserving the original mask times.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from functools import partial
import json
from pathlib import Path
import time

import jax
import numpy as np

from scripts.classical_lagged import lagged_rollout


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--dry-m1", action="store_true")
    args = parser.parse_args()
    panel = args.panel
    dest = panel / "continuations"
    jax.config.update("jax_enable_x64", True)
    solvers = {m: jax.jit(partial(lagged_rollout, substeps=80, order=m)) for m in range(1, 6)}
    header = ["order", "family", "simulation_id", "start", "archived_invalid", "invalid", "nonfinite"]
    if args.dry_m1:
        # Keep the GPU batch shape, with quiet water in the unused slots.
        with np.load(dest / "M1.npz") as f:
            active = f["reason"] == "dry"
            original = f["first_invalid_frame"]
            ids, families, indices = f["simulation_ids"], f["families"], f["indices"]
            e, x, h = np.zeros_like(f["eta"]), np.zeros_like(f["xi"]), f["depths"]
        for j in np.flatnonzero(active):
            block, col = divmod(indices[j], 32)
            with np.load(panel / f"M1/model/{families[j]}_{block * 32:04d}.npz") as f:
                np.testing.assert_equal(f["simulation_ids"][col], ids[j])
                e[j], x[j] = f["eta"][-1, col], f["xi"][-1, col]
        dry = np.full(len(ids), -1)
        nonfinite = dry.copy()
        for frame in range(1250, int(original[active].max()) + 40, 10):
            a, b = jax.device_get(solvers[1](e, x, h, np.arange(frame, frame + 11) * 0.8))
            finite = np.isfinite(a[1:]).all(-1) & np.isfinite(b[1:]).all(-1)
            for event, mask in ((dry, finite & (a[1:].min(-1) <= -h)), (nonfinite, ~finite)):
                hits = active & (event < 0) & mask.any(0)
                event[hits] = frame + 1 + mask[:, hits].argmax(0)
            e, x = a[-1], b[-1]
            if (nonfinite[active] > 0).all():
                break
        np.testing.assert_array_equal(dry[active], original[active])
        if (nonfinite[active] <= dry[active]).any():
            raise RuntimeError("Did not recover a nonfinite frame after each M1 depth failure")
        with (dest / "dry-m1.csv").open("w") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows((1, families[j], ids[j], 1250, original[j], dry[j], nonfinite[j])
                             for j in np.flatnonzero(active))
        raise SystemExit

    table = dest / "replay.csv"
    recovered = set()
    if table.exists():
        with table.open() as file:
            recovered = {(int(r["order"]), r["family"], int(r["simulation_id"])) for r in csv.DictReader(file)}
    jobs = []
    for score in sorted((panel / "scores_pad2").glob("*.json")):
        record = json.loads(score.read_text())
        family = record["family"]
        for offset in range(0, len(record["simulation_ids"]), 32):
            block = slice(offset, offset + 32)
            for m in solvers:
                with np.load(panel / f"M{m}/model/{family}_{offset:04d}.npz") as f:
                    ids = f["simulation_ids"]
                    np.testing.assert_array_equal(ids, record["simulation_ids"][block])
                    bad = ~f["valid"]
                    missing = [j for j in np.flatnonzero(bad.any(0)) if (m, family, ids[j]) not in recovered]
                    if not missing:
                        continue
                    h, eta, xi = f["depths"], f["eta"], f["xi"]
                    for j in missing:
                        hit = int(bad[:, j].argmax())
                        # The first failed observation may itself be on a checkpoint.
                        k = (hit - 1) // 250
                        jobs.append((m, family, int(ids[j]), hit, 250 * k, eta[k, j:j+1], xi[k, j:j+1], h[j:j+1]))

    def replay(order: int, family: str, sid: int, original: int, start: int, e: np.ndarray,
               x: np.ndarray, depth: np.ndarray) -> tuple[int, str, int, int, int, int, int]:
        """Return frame indices so ties and the previous saved time are unambiguous."""
        invalid = 0
        for frame in range(start, original + 250, 10):
            grid = np.arange(frame, frame + 11) * 0.8
            a, b = jax.device_get(solvers[order](e, x, depth, grid))
            finite = np.isfinite(a[1:, 0]).all(-1) & np.isfinite(b[1:, 0]).all(-1)
            if not invalid:
                bad = ~finite | (a[1:, 0].min(-1) <= -depth[0])
                if bad.any():
                    invalid = frame + 1 + int(bad.argmax())
            if not finite.all():
                return order, family, sid, start, original, invalid, frame + 1 + int((~finite).argmax())
            e, x = a[-1], b[-1]
        raise RuntimeError(f"M{order} {family} {sid} still finite 200 time units after the archived failure")

    jobs.sort(key=lambda j: (j[3] - j[4]) * (j[0] + 1), reverse=True)
    print(f"Replaying {len(jobs)} segments on {jax.devices()}", flush=True)
    tic = time.monotonic()
    with table.open("a") as file, ThreadPoolExecutor(args.workers) as pool:
        writer = csv.writer(file)
        if not file.tell():
            writer.writerow(header)
        for i, result in enumerate(as_completed([pool.submit(replay, *job) for job in jobs]), 1):
            writer.writerow(result.result())
            if i % 25 == 0 or i == len(jobs):
                file.flush()
                print(f"{i}/{len(jobs)} after {time.monotonic() - tic:.1f}s", flush=True)
