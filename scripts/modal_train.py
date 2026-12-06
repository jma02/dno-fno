"""Modal app to run the JAX DNO/FNO trainer on remote GPUs.

Workflow:
    # 0. Log in once:
    modal token new

    # 1. Upload a training dataset directory:
    modal run scripts/modal_train.py::upload_dataset --dataset outputs/paper_dataset/arrays

    # 2. Configure the approved recipe with explicit training arguments:
    modal run scripts/modal_train.py::train --help

    # 3. Download a finished run dir to local outputs/:
    modal run scripts/modal_train.py::download_run --run-name YOUR_RUN_NAME

    # Quick peek at what's on the volume:
    modal run scripts/modal_train.py::status

The volume keeps both input files and run outputs, so later runs reuse the upload.
MODAL_GPU (A100-80GB:1), MODAL_MEMORY_GIB (256) and MODAL_TIMEOUT_HOURS (4) set the GPU, the memory request and
the dispatch deadline; run with `modal run --detach` so the app outlives the local client.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Protocol, cast

import modal  # pyright: ignore[reportMissingImports]

APP_NAME = "dno-fno-train"
VOLUME_NAME = "dno-fno-train-data"
# GPU shape is fixed at decorator time in modal>=1.x (no with_options on Function);
# expose an env var so the caller can pick a shape without editing the file.
DEFAULT_GPU = os.environ.get("MODAL_GPU", "A100-80GB:1")
# Request only, no limit: the trainer memory-maps the whole dataset, and Modal bills the larger of request and use.
MEMORY_GIB = int(os.environ.get("MODAL_MEMORY_GIB", "256"))
TIMEOUT_SECONDS = int(float(os.environ.get("MODAL_TIMEOUT_HOURS", "4")) * 3600)
VOLUME_MOUNT = "/data"


class _ModalFunctionCall(Protocol):
    object_id: str


class _ModalTrainingFunction(Protocol):
    def spawn(self, **kwargs: object) -> _ModalFunctionCall: ...

    def remote(self, **kwargs: object) -> object: ...


REPO_ROOT = Path(__file__).resolve().parent.parent

image = (
    # CUDA devel base: fused_multiplier.py compiles its kernels with nvcc for the worker's GPU at first use.
    modal.Image.from_registry("nvidia/cuda:12.9.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    .pip_install(
        "numpy==2.4.2",
        "scipy==1.17.0",
        "tqdm>=4.66",
        "matplotlib>=3.8",
        "flax==0.12.6",
        "optax==0.2.5",
        "orbax-checkpoint==0.11.33",
        "jax[cuda12]==0.9.2",
    )
    .add_local_dir(REPO_ROOT / "train-jax-10m", remote_path="/repo/train-jax-10m", ignore=["build", "**/__pycache__"])
    .add_local_dir(REPO_ROOT / "models" / "fno-jax", remote_path="/repo/models/fno-jax")
    .add_local_dir(REPO_ROOT / "models" / "dno-net", remote_path="/repo/models/dno-net")
    .add_local_dir(REPO_ROOT / "solver", remote_path="/repo/solver")
    .add_local_dir(REPO_ROOT / "scripts", remote_path="/repo/scripts", ignore=["tests", "**/__pycache__"])
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={VOLUME_MOUNT: volume}, timeout=600)
def status() -> dict[str, list[str]]:
    """List dataset and run files currently on the volume."""
    import json
    import os

    out_dir = f"{VOLUME_MOUNT}/outputs"
    summary = {
        "datasets": [
            str(path.parent.relative_to(VOLUME_MOUNT))
            for path in sorted(Path(VOLUME_MOUNT).rglob("eta.npy"))
        ],
        "runs": sorted(os.listdir(out_dir)) if os.path.isdir(out_dir) else [],
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def upload_dataset(dataset: str) -> None:
    """Upload the dataset's NPY arrays and normalization stats at repo-relative paths."""
    dataset_path = Path(dataset).resolve()
    targets = sorted(dataset_path.glob("*.npy"))
    if not targets:
        raise ValueError(f"dataset directory contains no NPY arrays: {dataset_path}")
    targets.append(dataset_path / "stats.json")
    repo_root = REPO_ROOT.resolve()
    relative_targets = [
        (path, f"/{path.relative_to(repo_root).as_posix()}") for path in targets
    ]

    total_bytes = sum(path.stat().st_size for path, _ in relative_targets)
    print(
        f"Uploading {len(relative_targets):,} files "
        f"({total_bytes / 1e9:.2f} GB) -> volume {VOLUME_NAME!r}"
    )
    with volume.batch_upload(force=True) as batch:
        for path, remote in relative_targets:
            batch.put_file(str(path), remote)
    print("dataset upload complete.")


@app.function(
    gpu=DEFAULT_GPU,
    volumes={VOLUME_MOUNT: volume},
    timeout=TIMEOUT_SECONDS,
    startup_timeout=300,
    cpu=(8, 8),
    memory=MEMORY_GIB * 1024,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def run_training(
    *,
    dataset: str,
    run_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    modes: int,
    width: int,
    n_blocks: int,
    norm: str,
    model_kind: str,
    seed: int,
    latent: int,
    cs_mult_hidden: int,
    trainer_args: str,
    deadline_unix: float,
) -> dict[str, object]:
    import json
    import os
    import shlex
    import subprocess
    import sys
    import threading
    import time
    from time import perf_counter

    repo = Path("/repo")
    data_link = repo / "data"
    out_link = repo / "outputs"
    out_dir = Path(VOLUME_MOUNT) / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not data_link.exists():
        data_link.symlink_to(VOLUME_MOUNT)
    if not out_link.exists():
        out_link.symlink_to(out_dir)

    os.environ["PYTHONPATH"] = (
        "/repo:/repo/models/fno-jax:/repo/models/dno-net:/repo/train-jax-10m"
    )
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ["PYTHONUNBUFFERED"] = "1"  # the trainer's prints reach the app log as they happen, as in train_paper.sh
    for repo_path in (
        "/repo",
        "/repo/models/fno-jax",
        "/repo/models/dno-net",
        "/repo/train-jax-10m",
    ):
        if repo_path not in sys.path:
            sys.path.insert(0, repo_path)

    options = {
        "dataset": dataset,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "weight_decay": weight_decay,
        "width": width,
        "n_blocks": n_blocks,
        "norm": norm,
        "model": model_kind,
        "seed": seed,
        "run_name": run_name,
        "latent": latent,
        "cs_mult_hidden": cs_mult_hidden,
    }
    cmd = [
        sys.executable,
        "/repo/train-jax-10m/1d_dno_fno_jax_ema_grad.py",
        *(part for key, value in options.items() for part in (f"--{key}", str(value))),
    ]
    if model_kind == "fno":
        cmd.extend(["--modes", str(modes)])
    cmd.extend(shlex.split(trainer_args))

    print("$", " ".join(cmd))
    if time.time() >= deadline_unix:
        raise TimeoutError("Training dispatch deadline has already elapsed")
    started = perf_counter()
    # The trainer reads random rows, which page in from the volume one fault at a time; a sequential pass over
    # each field fills the page cache far sooner.
    warmers = [
        subprocess.Popen([
            sys.executable, "-c",
            "import sys, numpy as np\na = np.load(sys.argv[1], mmap_mode='r')\n"
            "for s in range(0, len(a), 16384): np.array(a[s:s + 16384])",
            f"/repo/{dataset}/{name}.npy",
        ])
        for name in ("eta", "xi", "gxi")
    ]
    # Commit completed artifacts periodically; the independent deadline also holds
    # while a volume commit is blocked.
    proc = subprocess.Popen(cmd, cwd="/repo", env=os.environ.copy())
    deadline_timer = threading.Timer(max(0.0, deadline_unix - time.time()), proc.kill)
    deadline_timer.daemon = True
    commit_interval_s = 300.0
    next_commit = time.monotonic() + commit_interval_s
    try:
        deadline_timer.start()
        while True:
            try:
                proc.wait(timeout=30.0)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() >= next_commit:
                    try:
                        volume.commit()
                    except Exception as e:
                        print(f"[modal] periodic volume.commit() failed: {e!r}")
                    next_commit = time.monotonic() + commit_interval_s
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        deadline_timer.cancel()
        for warmer in warmers:
            warmer.kill()
        try:
            volume.commit()
        except Exception as e:
            print(f"[modal] final volume.commit() failed: {e!r}")
    completed_returncode = proc.returncode if proc.returncode is not None else -1
    elapsed = perf_counter() - started

    summary_path = Path(VOLUME_MOUNT) / "outputs" / run_name / "summary.json"
    summary: dict[str, object] = {}
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())

    print(f"training finished in {elapsed:.0f}s, returncode={completed_returncode}")
    if completed_returncode != 0:
        raise RuntimeError(
            f"trainer exited with returncode={completed_returncode} "
            f"(run_name={run_name}, elapsed={elapsed:.0f}s)"
        )
    return {
        "returncode": completed_returncode,
        "runtime_seconds": elapsed,
        "run_name": run_name,
        "run_dir_on_volume": f"/outputs/{run_name}",
        "summary": summary,
    }


@app.local_entrypoint()
def train(
    dataset: str,
    run_name: str = "",
    epochs: int = 1,
    batch_size: int = 1024,
    lr: float = 2e-5,
    weight_decay: float = 1e-4,
    modes: int = 64,
    width: int = 64,
    n_blocks: int = 4,
    norm: str = "scale",
    model_kind: str = "fno",
    seed: int = 0,
    latent: int = 64,
    cs_mult_hidden: int = 32,
    trainer_args: str = "",
    spawn: bool = False,
) -> None:
    """Local entrypoint: dispatch a training run on a Modal GPU worker.

    GPU shape is taken from the ``MODAL_GPU`` env var at module import time
    (defaults to ``A100-80GB:1``). Set it before invoking modal CLI to override it.
    """
    from datetime import datetime
    from time import time

    if not run_name:
        run_name = datetime.now().strftime("fno_jax_10m_%Y%m%d_%H%M%S")
    print(f"run_name = {run_name}")
    print(f"gpu      = {DEFAULT_GPU}")

    call_kwargs: dict[str, object] = dict(
        dataset=dataset,
        run_name=run_name,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        weight_decay=weight_decay,
        modes=modes,
        width=width,
        n_blocks=n_blocks,
        norm=norm,
        model_kind=model_kind,
        seed=seed,
        latent=latent,
        cs_mult_hidden=cs_mult_hidden,
        trainer_args=trainer_args,
        deadline_unix=time() + TIMEOUT_SECONDS,
    )
    remote_training = cast(_ModalTrainingFunction, run_training)
    if spawn:
        call = remote_training.spawn(**call_kwargs)
        print(f"function_call_id = {call.object_id}")
        return

    result = remote_training.remote(**call_kwargs)
    import json

    print(json.dumps(result, indent=2, default=str))


@app.local_entrypoint()
def download_run(run_name: str, target_dir: str = "outputs") -> None:
    """Pull a single run's artifacts back from the volume."""
    out = Path(target_dir).resolve() / run_name
    out.mkdir(parents=True, exist_ok=True)
    prefix = f"/outputs/{run_name}"
    print(f"Downloading {prefix} -> {out}/")
    pulled = 0
    for entry in volume.iterdir(prefix):
        rel = entry.path[len(prefix) :].lstrip("/")
        local = out / rel
        local.parent.mkdir(parents=True, exist_ok=True)
        if entry.type.name == "DIRECTORY":
            local.mkdir(exist_ok=True)
            continue
        size_gb = (entry.size or 0) / 1e9
        print(f"  {entry.path}  ({size_gb:.3f} GB) -> {local}")
        with open(local, "wb") as f:
            for chunk in volume.read_file(entry.path):
                f.write(chunk)
        pulled += 1
    print(f"done; pulled {pulled} files.")


@app.function(volumes={VOLUME_MOUNT: volume}, timeout=300)
def tail_log(run_name: str, lines: int = 60) -> str:
    """Print the tail of train_log.jsonl for a given run."""
    p = Path(VOLUME_MOUNT) / "outputs" / run_name / "train_log.jsonl"
    if not p.exists():
        msg = f"no log at {p}"
        print(msg)
        return msg
    text = p.read_text(encoding="utf-8").splitlines()
    tail = "\n".join(text[-lines:])
    print(tail)
    return tail
