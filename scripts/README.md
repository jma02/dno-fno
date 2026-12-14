# Script entrypoints

## Training

The paper trainer is `train-jax-10m/1d_dno_fno_jax_ema_grad.py`.
It supports CS-DNO and an FNO baseline. Run the paper CS-DNO recipe through
[`train_paper.sh`](train_paper.sh):

```sh
CUDA_VISIBLE_DEVICES=0 RUN_NAME=paper_csdno bash scripts/train_paper.sh
```

The launcher works from any directory. Relative paths are resolved from the
repository root; absolute paths work too. Its overrides are:

| Variable | Default |
|---|---|
| `DATASET` | `outputs/paper_dataset/arrays` |
| `OUTPUT_ROOT` | `outputs` |
| `RUN_NAME` | `paper_csdno` |
| `STOP_AFTER_EPOCH` | `1` |
| `CUDA_VISIBLE_DEVICES` | `0` |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | `0.40` |

Logs go to `$OUTPUT_ROOT/$RUN_NAME/launch.log`. Use a new run name to start
from scratch. An existing `latest_ckpt` is restored automatically.

The recipe uses gradient EMA, weight EMA, data and physics losses, and detached
rollout supervision with M6 targets. Its initial learning-rate schedule spans
one epoch with peak `8e-5`, followed by an `8e-6` continuation rate. Set
`STOP_AFTER_EPOCH` above the saved epoch to continue, or to `0` to run to the
60-epoch limit. Validation early-stopping patience is 5 epochs.

For a fresh experiment, call the trainer with a new `--run_name`. Its defaults
are `--epochs 1 --lr 2e-5`; `--schedule_epochs` can set a separate schedule
horizon, and `--stop_after_epoch` limits execution without changing that schedule.
Use `--model cs_dno --norm scale` for CS-DNO or `--model fno` for the baseline.
CS-DNO computes the analytic `G0` and `G1` terms in float64, including during
training rollouts, then casts each term back to the network dtype.

```sh
uv run --no-sync python train-jax-10m/1d_dno_fno_jax_ema_grad.py --help
```

Runs save `config.json`, `train_log.jsonl`, `summary.json`, `latest_ckpt/`, and
`best_val_ckpt/`. Once weight averaging starts, `weight_ema_ckpt/` holds the
latest averaged inference weights. `latest_ckpt/` includes the optimizer and
both EMA states; `best_val_ckpt/` contains the training state at the epoch
selected by validation loss. Use `--checkpoint weight_ema` for EMA rollouts in
`solver/evals/eval_suite.py`.

## Google Compute Engine

[`gcp_train.py`](gcp_train.py) targets an **existing** Compute Engine VM via
`gcloud compute ssh`. It does not provision or stop VMs, change IAM or billing,
or require a bucket. Use `gpu` for an NVIDIA GPU with a CUDA 12-compatible
driver, or `tpu` for a single-host, Compute Engine-managed TPU on a TPU image.
The latter supports the float32 FNO baseline, **not** the float64 CS-DNO/MLP,
Hadamard, or online rollout-training paths. There is no CPU fallback.

On the workstation, have `gcloud` authenticated, Git, Python 3 and `rsync`.
On first use, connect once with `gcloud compute ssh` to finish SSH key setup
before streaming the code or dataset.
On the VM, have SSH access, Bash, `rsync` and `uv` (on PATH or in
`~/.local/bin`), and enough writable disk for the arrays, environment and
checkpoints. The default paper arrays alone are about 90 GiB. Use a dedicated
`GCP_WORKDIR` on an attached persistent disk to retain data independently of
the VM; otherwise the default is `dno-fno-cloud` under the remote user's home.

From the checkout root, for a GPU:

```bash
export GCP_PROJECT=dno-fno GCP_ZONE=YOUR_ZONE GCP_VM=YOUR_GPU_VM
# Optional: export GCP_WORKDIR=/mnt/persistent/dno-fno
python3 scripts/gcp_train.py setup gpu
python3 scripts/gcp_train.py upload-dataset outputs/paper_dataset/arrays paper
python3 scripts/gcp_train.py train --detach gpu paper cs_gpu_01 -- --model cs_dno --batch_size 16
python3 scripts/gcp_train.py status
python3 scripts/gcp_train.py logs cs_gpu_01
python3 scripts/gcp_train.py download-run cs_gpu_01
```

For a TPU, point `GCP_VM` and `GCP_ZONE` at the TPU host instead:

```bash
python3 scripts/gcp_train.py setup tpu
# Skip the upload if this workspace already contains the staged dataset.
python3 scripts/gcp_train.py upload-dataset outputs/paper_dataset/arrays paper
python3 scripts/gcp_train.py train tpu paper fno_tpu_01 -- --model fno
python3 scripts/gcp_train.py download-run fno_tpu_01
```

`setup` transfers the committed training source (`HEAD`) and installs the
locked `cuda` or `tpu` extra into its own VM environment. Rerun it after
committing trainer changes, not while jobs are using that workspace. Upload
copies only top-level `*.npy` and optional `stats.json`; rerun an interrupted
upload with the same source and name. Published datasets are not overwritten.

`train BACKEND DATASET RUN -- ...` forwards native trainer flags; the harness
sets `--dataset`, `--output_root`, and `--run_name`. By default
it trains from scratch for one full epoch at `2e-5`; it refuses an existing
run name. The GPU example selects the CS-DNO architecture, not the full paper
recipe. Without `--detach`, logs stream and the trainer's exit code is returned.
For detached runs, `status` reports the exit code (`0` is success); no exit
code means the job hasn't reported completion, including if the VM died.
Download after completion to a new `outputs/RUN` (or use `--target-dir`).
Then run the [rollout evaluation](#evaluation) on CPU/GPU with `--checkpoint best`
and the same dataset; use `weight_ema` only for a run that saved EMA weights.
VM uptime and disk charges are managed separately from this harness.

## Dataset assembly

Generate the requested number of accepted simulations for each chosen family.
Generation uses `--seed` (default `2026072210`), not a train/validation/test split:

```sh
uv run --no-sync python -m scripts.generate_paper_dataset --family stokes \
  --num-simulations 100 --batch-size 32 \
  --output-root outputs/paper_dataset/generated
```

The count above is a small example; choose each family's count explicitly.
The other family names are `tanaka`, `benjamin_feir`, and `jonswap_tma`.
Add `--gpu` to generate on an NVIDIA GPU.
Generation saves self-contained, resumable NPZ batches, not summary files.
For JONSWAP, make `--batch-size` large enough to sort a full parameter group by
rollout length, while `--solver-batch-size` limits how many run on the GPU at once.
For 18,432 simulations across the current 27 groups, use 683 and 128 respectively.
`build_paper_dataset.py` contains all assembly and split logic: it recursively
reads `batch_*.npz` under each `--input-root` (repeat to pool directories).
It uses every completed batch present, even before generation reaches its quota.
Whole accepted simulations get a global 80/10/10 train/validation/test split with
seed `42`; change it with `--seed`, `--validation-fraction`, and `--test-fraction`.

```sh
uv run --no-sync python -m scripts.build_paper_dataset \
  --input-root outputs/paper_dataset/generated \
  --output-root outputs/paper_dataset/arrays
```

Export to a new directory; existing arrays are not overwritten. Existing completed
batches can be exported again without rerunning simulations. Storage depends on
the chosen simulation counts and retained frames: the three float32 fields alone
need `12 × rows × grid_points` bytes.

Training takes the array directory as `--dataset`. Normalization
is fitted on training rows only, then reused for validation/test. Each epoch
shuffles all retained training rows together, without family reweighting or
one-frame-per-simulation sampling. Simulation counts and retained-frame counts
therefore determine each family's contribution to training.

## Evaluation

The JAX evaluator compares a checkpoint with M6 reference trajectories on held-out
initial conditions:

```sh
uv run --no-sync python -m solver.evals.eval_suite \
  --run_dir outputs/paper_csdno --dataset outputs/paper_dataset/arrays \
  --checkpoint weight_ema --n_ics 4 --gpu
```

It evaluates all four families by default; `--families stokes tanaka` selects
a subset. `--n_ics` applies to each family and must fit the available test split.
Use `--rollout_batch_size` to limit GPU memory. Omit `--gpu` for CPU execution.
Pass a previous evaluation directory as `--truth_cache` to reuse reference
trajectories when the initial conditions and solver settings agree.

Compare two saved evaluation archives directly:

```sh
uv run --no-sync python scripts/compare_paired_translation_errors.py \
  --baseline outputs/baseline/eval_suite/tanaka_trajs.npz \
  --candidate outputs/candidate/eval_suite/tanaka_trajs.npz \
  --output outputs/paired_translation_errors.json
```
