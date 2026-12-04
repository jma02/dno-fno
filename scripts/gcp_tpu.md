# Train the FNO baseline on a Cloud TPU

Use a single-host Compute Engine TPU VM and the `tpu` extra, not the CUDA paper
launcher. The FNO network and its spectral loss use float32/complex64 on TPU.
The CS-DNO and MLP analytic baselines, Hadamard regularization, and online M6
rollout supervision require float64; the trainer rejects them on TPU rather
than silently changing the physics. Generate labels and evaluate rollouts on
CPU/GPU as usual.

## Hardware check (no dataset)

From the checkout root, choose a project with billing linked and the Compute
Engine API enabled. The separate Cloud TPU API is not needed. Check the
[Compute Engine quota](https://console.cloud.google.com/iam-admin/quotas) for
`Preemptible TPU v6e` in `us-east1`; quota does not guarantee capacity. Free
trial accounts cannot request quota increases.

```bash
project=dno-fno
zone=us-east1-d
vm=dno-fno-tpu-smoke
```

**Billable:** the following creates one Spot v6e chip. The VM and its boot disk
are deleted on preemption or after 30 minutes of running. Do not store anything
irreplaceable there. See [Spot prices](https://cloud.google.com/spot-vms/pricing);
disk and network charges are separate.

```bash
gcloud compute instances create "$vm" --project="$project" --zone="$zone" \
  --machine-type=ct6e-standard-1t --provisioning-model=SPOT \
  --image-project=ubuntu-os-accelerator-images \
  --image-family=ubuntu-accel-2204-amd64-tpu-v5e-v5p-v6e \
  --boot-disk-type=hyperdisk-balanced --boot-disk-size=32GB --boot-disk-auto-delete \
  --maintenance-policy=TERMINATE --instance-termination-action=DELETE \
  --max-run-duration=30m --no-service-account --no-scopes
```

With SSH access to this VM, transfer the committed Python source and lockfile,
not the whole working tree. The `uv` binary below is from an x86-64 Linux host.
No Cloud Storage bucket or credentials on the VM are needed.

```bash
set -o pipefail
git archive HEAD -- .python-version pyproject.toml uv.lock README.md \
  ':(glob)models/**/*.py' ':(glob)solver/**/*.py' ':(glob)train-jax-10m/**/*.py' |
  gcloud compute ssh "$vm" --project="$project" --zone="$zone" \
    --command='mkdir -p ~/dno-fno && tar -x -C ~/dno-fno'
gcloud compute scp "$(command -v uv)" "$vm:~/uv" --project="$project" --zone="$zone"
gcloud compute ssh "$vm" --project="$project" --zone="$zone"
```

Inside the VM, check the devices, then run the real FNO forward/backward pass
on synthetic inputs. `JAX_PLATFORMS=tpu` makes a missing TPU an error.

```bash
cd ~/dno-fno
~/uv sync --locked --extra tpu --python 3.11
export JAX_PLATFORMS=tpu
~/uv run --no-sync python -c 'import jax; print(jax.devices())'
~/uv run --no-sync pytest -q train-jax-10m/tests/tests_losses.py::test_float32_fno_training_gradient
```

After `exit`, to end charges early, delete **only this disposable VM** from
the workstation: `gcloud compute instances delete "$vm" --project="$project" --zone="$zone"`.

## Full training (separate allocation)

Do not use the 32 GB, 30-minute smoke VM. Size the disk **and** runtime for the
full epoch and checkpoint transfer. The default paper arrays here are about
90 GiB; allow at least 150 GB for that dataset, the environment, and outputs.
The trainer memory-maps local `.npy` files, not `gs://` URLs. Stage the full
array directory on the training VM (for example, with `gcloud compute scp
--recurse`), and use a fresh run directory:

```bash
cd ~/dno-fno
export JAX_PLATFORMS=tpu
~/uv run --no-sync python train-jax-10m/1d_dno_fno_jax_ema_grad.py \
  --dataset "$HOME/arrays" --model fno --norm scale --epochs 1 --lr 2e-5
```

Without `--run_name` the trainer generates a timestamped name. Copy the
completed run directory (including `best_val_ckpt`) off the VM before deletion;
a Spot VM can be lost before its first epoch checkpoint. On the CPU/GPU
workstation, evaluate the restored run against the same test split:

```bash
uv run --no-sync python -m solver.evals.eval_suite \
  --run_dir "outputs/$RUN_NAME" --dataset outputs/paper_dataset/arrays \
  --checkpoint best --n_ics 4
```
