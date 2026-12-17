"""Continue each lagged CS order still valid at T=1000 after a surrogate failure.

Run python -m scripts.continue_long_orders PANEL --pack once, then use
--orders 1 2 ... to run or resume disjoint groups of nonempty orders.
Each checkpoint records the first invalid frame (time = 0.8 * frame),
or -1 while the trajectory remains valid. Only M1–M5 use this solver.
"""

import argparse
from collections.abc import Iterator
from functools import partial
import json
from pathlib import Path
import time

import jax
import numpy as np

from scripts.classical_lagged import lagged_rollout


def continue_order(directory: Path, order: int) -> Iterator[bool]:
    """Advance one original ten-interval chunk per turn on a shared device."""
    path = directory / f"M{order}.npz"
    with np.load(path) as archive:
        data = dict(archive)
    frame = int(data["frame"])
    failed = data["first_invalid_frame"]
    solve = jax.jit(partial(lagged_rollout, substeps=80, order=order))
    start = time.monotonic()
    initial = frame
    while np.any(failed < 0):
        # Preserve the batch shape after failures. Shrinking it can change FFT roundoff.
        times = np.arange(frame, frame + 11) * 0.8
        eta, xi = jax.device_get(solve(data["eta"], data["xi"], data["depths"], times))
        finite = np.isfinite(eta[1:]).all(-1) & np.isfinite(xi[1:]).all(-1)
        invalid = ~finite | (eta[1:].min(-1) <= -data["depths"])
        hits = np.flatnonzero((failed < 0) & invalid.any(0))
        first = invalid[:, hits].argmax(0)
        failed[hits] = frame + 1 + first
        data["reason"][hits] = np.where(finite[first, hits], "dry", "nonfinite")
        frame += 10
        data["eta"], data["xi"] = eta[-1], xi[-1]
        if hits.size or frame % 50 == 0 or frame == initial + 10:
            data["frame"] = np.array(frame)
            temp = path.with_suffix(".partial.npz")
            np.savez(temp, **data)
            temp.replace(path)
            print(f"M{order} t={frame * 0.8:g}  {np.sum(failed < 0)}/{len(failed)} still valid  "
                  f"elapsed {time.monotonic() - start:.1f}s", flush=True)
            for i in hits:
                print(f"  {data['families'][i]} {data['simulation_ids'][i]} "
                      f"first invalid t={failed[i] * 0.8:g} ({data['reason'][i]})", flush=True)
        yield bool(np.any(failed < 0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pack", action="store_true")
    mode.add_argument("--orders", nargs="+", type=int, choices=range(1, 6))
    args = parser.parse_args()
    root = args.panel / "continuations"
    if args.pack:
        root.mkdir(exist_ok=True)
        by_family = {
            family: json.loads((args.panel / "scores_pad2" / f"{family}.json").read_text())
            for family in ("stokes", "tanaka", "benjamin_feir", "jonswap_tma")
        }
        for m in range(1, 6):
            rows = []
            for family, scores in by_family.items():
                failures = np.asarray(scores["first_model_invalid_t"], dtype=float)
                for offset in range(0, len(failures), 32):
                    block = slice(offset, offset + 32)
                    candidates = np.isfinite(failures[block])
                    if not candidates.any():
                        continue
                    source = args.panel / f"M{m}" / "model" / f"{family}_{offset:04d}.npz"
                    with np.load(source) as f:
                        ids = f["simulation_ids"]
                        np.testing.assert_array_equal(ids, scores["simulation_ids"][block])
                        np.testing.assert_array_equal(f["times"], np.arange(6) * 200)
                        selected = np.flatnonzero(candidates & f["valid"].all(0))
                        if selected.size:
                            h, e, x = f["depths"], f["eta"][-1], f["xi"][-1]
                            rows.extend((family, offset + i, ids[i], failures[offset + i], h[i], e[i], x[i])
                                        for i in selected)
            print(f"M{m} eligible: {len(rows)}", flush=True)
            if rows:
                names = ("families", "indices", "simulation_ids", "surrogate_failure_t", "depths", "eta", "xi")
                with (root / f"M{m}.npz").open("xb") as output:
                    np.savez(output, **dict(zip(names, zip(*rows), strict=True)), frame=1250,
                             first_invalid_frame=np.full(len(rows), -1), reason=np.zeros(len(rows), dtype="U9"))
    else:
        jax.config.update("jax_enable_x64", True)
        print(jax.local_devices(), flush=True)
        workers = [continue_order(root, m) for m in dict.fromkeys(args.orders)]
        while workers:
            workers = [worker for worker in workers if next(worker, False)]
