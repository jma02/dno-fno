"""Run a bounded set of M6 reference batches for the 1,024-wave panel.

Export the same ICs as scripts/test_panel_1024.sh with build_test_panel.py
--export-ics outputs/test_panel_s004_1024_T200/benjamin_feir_ics.npz, then run
MODAL_PROFILE=jma02 modal run scripts/modal_test_panel.py
"""
from collections.abc import Iterator
import io
from pathlib import Path
import time
import zipfile

import modal

ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "outputs/test_panel_s004_1024_T200"
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]==0.9.2", "numpy==2.4.2", "matplotlib>=3.8")
    .env({"JAX_PLATFORMS": "cuda", "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONPATH": "/repo"})
)
for name in ("dno_series_jax.py", "time_integrator.py"):
    image = image.add_local_file(ROOT / "solver/solvers" / name, f"/repo/solver/solvers/{name}")
app = modal.App("dno-s004-bf-references", include_source=False)


@app.function(image=image, gpu="A100", cpu=(1, 2), memory=(4096, 8192), max_containers=1,
              timeout=5100, startup_timeout=120, scaledown_window=5, serialized=True, include_source=False)
def references(payload: bytes, deadline: float) -> Iterator[tuple[int, bytes]]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from solver.solvers import time_integrator as ti

    jax.config.update("jax_enable_x64", True)
    print(jax.devices(), flush=True)
    with np.load(io.BytesIO(payload)) as archive:
        data = dict(archive)
    times = jnp.asarray(data["times"])
    ids = data["simulation_ids"]
    # Start at the far end, away from the local worker. Leave time for the last transfer.
    elapsed = 0.0
    for start in reversed(range(0, len(ids), 16)):
        if time.time() + 1.1 * elapsed + 15 > deadline:
            break
        batch = slice(start, start + 16)
        state = ti.State(jnp.asarray(data["eta"][batch]), jnp.asarray(data["xi"][batch]))
        params = ti.make_solver_params(state.eta.shape[-1], float(data["length"]),
                                       jnp.asarray(data["depths"][batch, None]),
                                       filter_fraction=float(data["filter_fraction"]))
        before = time.monotonic()
        result = ti.rollout(state, times, params, save_gxi=True, substeps_per_interval=int(data["substeps"]),
                            method="gl2_if", implicit_iterations=4, zero_mean_xi=True)
        fields = {key: np.asarray(result[key]) for key in ("eta", "xi", "gxi")}
        elapsed = time.monotonic() - before
        buf = io.BytesIO()
        np.savez(buf, allow_pickle=False, simulation_ids=ids[batch], wall_s=elapsed, **fields)
        print(f"Batch {start} took {elapsed:.1f} s", flush=True)
        yield start, buf.getvalue()


@app.local_entrypoint()
def main() -> None:
    chunks = PANEL / "extra/benjamin_feir_chunks"
    chunks.mkdir(exist_ok=True)
    payload = (PANEL / "benjamin_feir_ics.npz").read_bytes()
    for start, contents in references.remote_gen(payload, time.time() + 5000):
        path = chunks / f"{start:05d}.npz"
        with zipfile.ZipFile(io.BytesIO(contents)) as result:
            if result.testzip() is not None:
                raise ValueError(f"Corrupt batch {start}")
        temporary = path.with_suffix(".part")
        temporary.write_bytes(contents)
        temporary.replace(path)
        print(f"Saved {path}", flush=True)
