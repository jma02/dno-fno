"""Exercise the real archive, rsync transport and job shell without GCP or accelerators."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

HARNESS = Path(__file__).resolve().parents[1] / "gcp_train.py"


@pytest.mark.skipif(not shutil.which("rsync"), reason="the GCP harness requires rsync")
def test_stage_dispatch_and_retrieve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "remote home"
    tools = tmp_path / "tools"
    home.mkdir()
    tools.mkdir()
    for tool, script in {
        "gcloud": """#!/bin/bash
set -eu
[[ $1 == compute && $2 == ssh && $3 == cloudvm && $4 == --project=local && $5 == --zone=zone ]]
[[ $6 == --command=* && $7 == -- && $8 == -T ]]
export HOME="$FAKE_VM_HOME"
cd "$HOME"
exec bash -c "${6#--command=}"
""",
        "uv": """#!/bin/bash
set -eu
[[ -f uv.lock && -f train-jax-10m/1d_dno_fno_jax_ema_grad.py ]]
case "$UV_PROJECT_ENVIRONMENT:$*" in
  '.venv-gpu:sync --locked --no-dev --extra cuda --python 3.11'|'.venv-tpu:sync --locked --no-dev --extra tpu --python 3.11') ;;
  *) exit 2 ;;
esac
mkdir -p "$UV_PROJECT_ENVIRONMENT/bin"
ln -sf "$(command -v fake-python)" "$UV_PROJECT_ENVIRONMENT/bin/python"
""",
        "fake-python": """#!/bin/bash
set -eu
[[ $1 != -c ]] || exit 0
[[ -f "$1" ]]
printf '%s\\n' "$JAX_PLATFORMS" "$@"
out="outputs/${!#}/best_val_ckpt/params"
mkdir -p "$out"
printf checkpoint > "$out/shard"
exit "${FAKE_EXIT:-0}"
""",
    }.items():
        path = tools / tool
        path.write_text(script)
        path.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_VM_HOME", str(home))
    cli = [sys.executable, str(HARNESS), "--project", "local", "--zone", "zone",
           "--vm", "cloudvm", "--workspace", "persistent disk/work"]

    def run(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run([*cli, *args], text=True, capture_output=True, check=check)

    for backend in ("gpu", "tpu"):
        run("setup", backend)
    source = tmp_path / "local arrays"
    source.mkdir()
    for filename in ("eta.npy", "xi.npy", "gxi.npy", "depth.npy", "x.npy", "family_id.npy",
                     "dataset_split.npy", "stats.json", "unrelated.txt"):
        (source / filename).write_text(filename)
    run("upload-dataset", str(source), "paper")
    workspace = home / "persistent disk/work"
    assert {f.name for f in (workspace / "datasets/paper").iterdir()} == {
        f.name for f in source.iterdir() if f.name != "unrelated.txt"
    }
    assert run("upload-dataset", str(source), "paper", check=False).returncode != 0
    for backend, platform in (("gpu", "cuda"), ("tpu", "tpu")):
        result = run("train", backend, "paper", backend, "--", "--model", "fno", "--seed", "3")
        assert f"\n{platform}\n" in result.stdout
        lines = run("logs", backend).stdout.splitlines()
        assert lines[-10:] == ["--model", "fno", "--seed", "3", "--dataset", "datasets/paper",
                               "--output_root", "outputs", "--run_name", backend]
        assert run("train", backend, "paper", backend, check=False).returncode != 0
    monkeypatch.setenv("FAKE_EXIT", "7")
    assert run("train", "tpu", "paper", "failed", check=False).returncode == 7
    assert "Dispatched" in run("train", "--detach", "tpu", "paper", "detached").stdout
    deadline = time.monotonic() + 5
    while "detached: 7" not in run("status").stdout:
        assert time.monotonic() < deadline, "detached worker did not report its trainer exit code"
        time.sleep(0.05)
    assert "failed: 7" in run("status").stdout
    target = tmp_path / "local outputs"
    run("download-run", "gpu", "--target-dir", str(target))
    assert (target / "gpu/best_val_ckpt/params/shard").read_text() == "checkpoint"
