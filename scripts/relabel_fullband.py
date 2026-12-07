"""Full-band Gxi labels for a saved dataset: the stored labels keep only k <= 128, while the exact operator of those
band-limited states has content up to k ~ 384 that the rollout feeds into xi_t through (G xi + eta_x xi_x)^2. Writes
OUT/gxi.npy with M6 pad 8 (the stored labels' settings) on 0 < k <= K_MAX, mean removed; every other array is a
symlink to the source. Run once per GPU with the same arguments and SHARD = 0, 1 (rows split in halves); shard 0
creates the files.
Usage: CUDA_VISIBLE_DEVICES=g uv run --no-sync python scripts/relabel_fullband.py SOURCE OUT SHARD
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solver.gen_data.pipeline.dno_target import compute_dno_target  # noqa: E402

jax.config.update("jax_enable_x64", True)
SOURCE, OUT, SHARD = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
K_MAX, CHUNK = 384, 2048
eta, xi, depth = (np.load(SOURCE / f"{name}.npy", mmap_mode="r") for name in ("eta", "xi", "depth"))
rows, nx = eta.shape
if SHARD == 0:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in SOURCE.iterdir():
        if path.name != "gxi.npy" and not (OUT / path.name).exists():
            (OUT / path.name).symlink_to(path.resolve())
    np.lib.format.open_memmap(OUT / "gxi.partial.npy", mode="w+", dtype=np.float32, shape=(rows, nx)).flush()
else:
    while not (OUT / "gxi.partial.npy").exists():
        time.sleep(5)
    time.sleep(30)
labels = np.load(OUT / "gxi.partial.npy", mmap_mode="r+")
keep = (np.arange(nx // 2 + 1) >= 1) & (np.arange(nx // 2 + 1) <= K_MAX)
label = jax.jit(lambda e, x, d: jnp.fft.irfft(jnp.where(keep, jnp.fft.rfft(compute_dno_target(
    e, x, d[:, None], nx=nx, length=2 * np.pi, dno_order=6, pad_factor=8, maximum_wavenumber=128.0,
    project_output=False)[2], axis=-1), 0.0), nx, axis=-1).astype(jnp.float32))
first, last = SHARD * rows // 2, (SHARD + 1) * rows // 2
started = time.perf_counter()
for a in range(first, last, CHUNK):
    b = min(a + CHUNK, last)
    pad = CHUNK - (b - a)  # one compiled shape: pad the final chunk by repeating its last row
    block = [np.concatenate((np.asarray(array[a:b], np.float64), np.repeat(np.asarray(array[b - 1:b], np.float64), pad, 0)))
             for array in (eta, xi, depth)]
    labels[a:b] = np.asarray(label(*block))[:b - a]
    if (a - first) // CHUNK % 500 == 0:
        done = b - first
        print(f"shard {SHARD}: {done}/{last - first} rows, {done / (time.perf_counter() - started):.0f} rows/s", flush=True)
labels.flush()
print(f"shard {SHARD} done in {(time.perf_counter() - started) / 60:.1f} min", flush=True)
