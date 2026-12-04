"""Stage datasets and run the JAX trainer on an existing Compute Engine GPU or TPU VM."""

from __future__ import annotations

import argparse
from functools import partial
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TRAINER = "train-jax-10m/1d_dno_fno_jax_ema_grad.py"
# Backend -> (uv extra, JAX platform). Explicit platforms prevent CPU fallback.
BACKENDS = {"gpu": ("cuda", "cuda"), "tpu": ("tpu", "tpu")}


def name(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise argparse.ArgumentTypeError("use a single name containing letters, digits, '.', '_' or '-'")
    return value


def remote(project: str, zone: str, vm: str, command: str, *, data: bytes | None = None) -> None:
    subprocess.run(
        ["gcloud", "compute", "ssh", vm, f"--project={project}", f"--zone={zone}",
         f"--command={command}", "--", "-T"],
        input=data, check=True,
    )


def main() -> None:
    # rsync supplies HOST and the server command. Keep the binary stream off a PTY.
    if sys.argv[1:2] == ["_rsync_ssh"]:
        project, zone, vm, *server = sys.argv[2:]
        remote(project, zone, vm, shlex.join(server))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("project", "zone", "vm"):
        env = f"GCP_{option.upper()}"
        default = os.getenv(env)
        parser.add_argument(f"--{option}", default=default, required=not default, help=f"or set {env}")
    parser.add_argument("--workspace", default=os.getenv("GCP_WORKDIR", "dno-fno-cloud"),
                        help="dedicated directory on the VM (absolute or relative to the SSH user's home)")
    commands = parser.add_subparsers(dest="action", required=True)
    setup = commands.add_parser("setup", help="install the committed trainer and locked backend dependencies")
    setup.add_argument("backend", choices=BACKENDS)
    upload = commands.add_parser("upload-dataset", help="stage NPY arrays and optional stats.json once")
    upload.add_argument("source", type=Path)
    upload.add_argument("dataset", type=name, help="dataset name on the VM")
    train = commands.add_parser("train", help="start a fresh run with native trainer arguments")
    train.add_argument("--detach", action="store_true", help="keep running after the SSH session closes")
    train.add_argument("backend", choices=BACKENDS)
    train.add_argument("dataset", type=name)
    train.add_argument("run", type=name)
    train.add_argument("trainer_args", nargs=argparse.REMAINDER)
    commands.add_parser("status", help="list staged datasets and named runs")
    commands.add_parser("logs", help="show the last 60 lines of a run").add_argument("run", type=name)
    download = commands.add_parser("download-run", help="fetch the run, including nested checkpoints")
    download.add_argument("run", type=name)
    download.add_argument("--target-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    ssh = partial(remote, args.project, args.zone, args.vm)
    workspace = Path(args.workspace)
    cd = f"cd {shlex.quote(str(workspace))}"
    transport = shlex.join([sys.executable, str(Path(__file__).resolve()), "_rsync_ssh", args.project, args.zone])
    rsync = ["rsync", "-rlts", "--partial-dir=.rsync-partial", "-e", transport]
    if sys.stdout.isatty():
        rsync.append("--info=progress2")

    if args.action == "setup":
        extra, platform = BACKENDS[args.backend]
        archive = subprocess.check_output([
            "git", "archive", "--format=tar.gz", "HEAD", "--", ".python-version", "pyproject.toml",
            "uv.lock", "README.md", ":(glob)train-jax-10m/**/*.py", ":(glob)models/**/*.py",
            ":(glob)solver/**/*.py",
        ], cwd=ROOT)
        ssh(f"set -e; mkdir -p -- {shlex.quote(str(workspace))}; {cd}; tar xzf -; mkdir -p datasets outputs; "
            'export PATH="$HOME/.local/bin:$PATH"; '
            f"UV_PROJECT_ENVIRONMENT=.venv-{args.backend} uv sync --locked --no-dev --extra {extra} --python 3.11; "
            f"JAX_PLATFORMS={platform} .venv-{args.backend}/bin/python -c 'import jax; print(jax.devices())'",
            data=archive)
    elif args.action == "upload-dataset":
        source = args.source.resolve()
        files = sorted(path for path in source.glob("*.npy") if path.is_file())
        missing = {"eta.npy", "xi.npy", "gxi.npy", "x.npy", "depth.npy", "family_id.npy", "dataset_split.npy"} - {
            path.name for path in files
        }
        if missing:
            parser.error(f"missing training arrays in {source}: {', '.join(sorted(missing))}")
        if (source / "stats.json").is_file():
            files.append(source / "stats.json")
        dest = f"datasets/{args.dataset}"
        staging = f"datasets/.{args.dataset}.upload"
        size = sum(f.stat().st_size for f in files) / 2**30
        print(f"Staging {len(files)} files ({size:.2f} GiB) on {args.vm} as {args.dataset}", flush=True)
        ssh(f"set -e; {cd}; if test -e {dest}; then echo 'Dataset already staged; use a new name' >&2; exit 1; fi; "
            f"mkdir -p -- {staging}")
        subprocess.run([*rsync, "--copy-links", "--", *map(str, files), f"{args.vm}:{workspace}/{staging}/"], check=True)
        # Only completed datasets become visible to train. A broken connection can resume the upload.
        ssh(f"set -e; {cd}; mv -nT -- {staging} {dest}; test ! -d {staging}")
    elif args.action == "train":
        _, platform = BACKENDS[args.backend]
        python = f".venv-{args.backend}/bin/python"
        dataset = f"datasets/{args.dataset}"
        run = f"outputs/{args.run}"
        flags = args.trainer_args
        command = shlex.join([python, TRAINER, "--norm", "scale", *(flags[1:] if flags[:1] == ["--"] else flags),
                              "--dataset", dataset, "--output_root", "outputs", "--run_name", args.run])
        print(f"[{args.vm}] JAX_PLATFORMS={platform} {command}", flush=True)
        worker = shlex.join(["bash", "-o", "pipefail", "-c",
                             f"export JAX_PLATFORMS={platform} PYTHONUNBUFFERED=1; "
                             f"{command} 2>&1 | tee {run}/launch.log; rc=$?; echo \"$rc\" > {run}/exit_code; exit \"$rc\""])
        if args.detach:
            worker = f"nohup {worker} </dev/null >/dev/null 2>&1 &"
        ssh(f"set -e; {cd}; test -x {python} || {{ echo 'Run setup for this backend first' >&2; exit 1; }}; "
            f"test -f {dataset}/eta.npy || {{ echo 'Dataset not staged' >&2; exit 1; }}; "
            f"mkdir -- {run}; {worker}")
        if args.detach:
            print(f"Dispatched {args.run} on {args.vm}; use 'logs {args.run}' or 'status'.")
    elif args.action == "status":
        ssh(f"set -e; {cd}; echo 'Datasets:'; ls -1 datasets; echo 'Runs (exit code):'; "
            'for d in outputs/*; do test -d "$d" || continue; '
            'printf "%s: " "${d##*/}"; if test -f "$d/exit_code"; then cat "$d/exit_code"; '
            "else echo 'no exit code yet'; fi; done")
    elif args.action == "logs":
        ssh(f"{cd} && tail -n 60 -- outputs/{args.run}/launch.log")
    elif args.action == "download-run":
        dest = args.target_dir.resolve() / args.run
        if dest.exists():
            parser.error(f"refusing to overwrite {dest}; use a different --target-dir")
        dest.parent.mkdir(exist_ok=True, parents=True)
        staging = dest.with_name(f".{dest.name}.download")
        subprocess.run([*rsync, "--", f"{args.vm}:{workspace}/outputs/{args.run}/", f"{staging}/"], check=True)
        staging.rename(dest)
        print(dest)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(exc.returncode)
