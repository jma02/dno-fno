"""Generate one paper-dataset family on Modal: one GPU worker per seed, each writing its batches to the volume.

    MODAL_PROFILE=jma02 modal run --detach scripts/modal_generate.py --family jonswap_tma --num-simulations 4608 \
        --seeds 2026111400,2026111401,2026111402,2026111403 --name paper_dataset_jonswap_slope_20261114
    MODAL_PROFILE=jma02 modal volume get dno-fno-generated paper_dataset_jonswap_slope_20261114 outputs/

Worker i writes <name>/<family>_worker_<i>/batches/<family>/batch_*.npz, the layout scripts/replace_family_rows.py reads.
"""
import os
import subprocess
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("jax[cuda12]==0.9.2", "numpy==2.4.2", "matplotlib>=3.8")
    .env({"XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONPATH": "/repo", "MPLBACKEND": "Agg"})
    .add_local_dir(ROOT / "solver", "/repo/solver", ignore=["**/tests", "**/__pycache__"])
    .add_local_file(ROOT / "scripts/generate_paper_dataset.py", "/repo/scripts/generate_paper_dataset.py")
)
volume = modal.Volume.from_name("dno-fno-generated", create_if_missing=True)
app = modal.App("dno-fno-generate", image=image)


@app.function(gpu=os.environ.get("DNO_MODAL_GPU", "H100!"), volumes={"/data": volume}, timeout=6 * 3600, retries=0,
              cpu=8, memory=65536)
def generate(family: str, num_simulations: int, seed: int, output_root: str, batch_size: int,
             solver_batch_size: int) -> int:
    code = subprocess.run(["python", "scripts/generate_paper_dataset.py", "--family", family, "--seed", str(seed),
                           "--num-simulations", str(num_simulations), "--output-root", f"/data/{output_root}",
                           "--batch-size", str(batch_size), "--solver-batch-size", str(solver_batch_size), "--gpu"],
                          cwd="/repo", check=False).returncode
    volume.commit()
    return code


@app.local_entrypoint()
def main(family: str, num_simulations: int, seeds: str, name: str, batch_size: int = 683,
         solver_batch_size: int = 128) -> None:
    calls = [generate.spawn(family=family, num_simulations=num_simulations, seed=int(seed),
                            output_root=f"{name}/{family}_worker_{index}", batch_size=batch_size,
                            solver_batch_size=solver_batch_size)
             for index, seed in enumerate(seeds.split(","))]
    print("return codes:", [call.get() for call in calls])
