# dno-fno

Neural approximations of the Dirichlet–Neumann operator (DNO) for periodic,
finite-depth water waves. The inputs are a one-dimensional surface elevation,
surface velocity potential, and depth. The underlying fluid flow is
two-dimensional, inviscid, and irrotational.

The repository contains a Craig–Sulem reference solver, Gauss–Legendre time
integration, four wave-family data generators, and JAX training and evaluation.
The CS-DNO network adds a learned Fourier correction to the analytic
`G0 + G1` terms; an FNO baseline is also available. Training combines data fit
with physical constraints and can add M6 targets at detached model rollout
states. It does not backpropagate through those trajectories.

Paper training arrays and trained checkpoints are not included.

## Install

Run these commands from the source checkout's root directory, with Python
3.11+ and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
```

This installs the CPU dependencies and development tools. For GPU training,
use Linux, an NVIDIA GPU, and a CUDA 12-compatible driver:

```bash
uv sync --locked --extra cuda
```

The workflow below uses float32 networks and float64 reference computations
and time integration. CPU execution is available for tests and small numerical
checks; the paper training launcher selects a GPU. For the float32 FNO baseline
on a single-host Cloud TPU, see [the Compute Engine TPU guide](scripts/gcp_tpu.md).

## Generate data

This example generates 100 accepted simulations per family, then assembles
their saved states into training arrays:

```bash
for family in stokes tanaka benjamin_feir jonswap_tma; do
  uv run --no-sync python -m scripts.generate_paper_dataset \
    --family "$family" --num-simulations 100 --batch-size 8 --gpu \
    --output-root outputs/paper_dataset/generated
done
uv run --no-sync python -m scripts.build_paper_dataset \
  --input-root outputs/paper_dataset/generated \
  --output-root outputs/paper_dataset/arrays
```

Choose counts for the intended experiment; equal simulation counts do not
produce equal numbers of training rows. The builder assigns whole simulations
to train/validation/test splits, 80/10/10 by default. Normalization is fitted
on training rows only. See the [dataset guide](solver/gen_data/README.md) for
sampling, acceptance checks, and storage.

## Train and evaluate

For an existing Google Compute Engine GPU or single-host TPU VM, use the
[remote training harness](scripts/README.md#google-compute-engine). It stages
the dataset once per workspace and downloads runs with their checkpoints.

Run the paper CS-DNO recipe with gradient EMA and weight EMA:

```bash
CUDA_VISIBLE_DEVICES=0 RUN_NAME=paper_csdno \
  bash scripts/train_paper.sh
```

The default dataset is `outputs/paper_dataset/arrays`; results go to
`outputs/paper_csdno`. Override these with `DATASET`, `OUTPUT_ROOT`, and
`RUN_NAME`. The launcher stops after epoch 1 by default. A repeated invocation
resumes from `latest_ckpt`; set `STOP_AFTER_EPOCH` above the saved epoch to
continue. Use a new run name for fresh initialization.

Evaluate the latest averaged weights on held-out initial conditions:

```bash
uv run --no-sync python -m solver.evals.eval_suite \
  --run_dir outputs/paper_csdno --dataset outputs/paper_dataset/arrays \
  --checkpoint weight_ema --n_ics 4 --gpu
```

Evaluation requires at least `n_ics` test simulations in each selected family.
It saves trajectories, errors, and failure counts under the run's `eval_suite/`
directory. The [script guide](scripts/README.md) describes the training
schedule, configuration options, and reference caching.

Each run saves `config.json`, `train_log.jsonl`, `summary.json`, and checkpoints:

| Directory | Contents |
|---|---|
| `latest_ckpt/` | Full state for resuming, including optimizer and both EMAs. |
| `best_val_ckpt/` | Full state at the epoch with the lowest validation loss. |
| `weight_ema_ckpt/` | Latest averaged inference weights, once averaging has started. |

`--checkpoint weight_ema` selects averaged weights. `--checkpoint best` selects
the raw parameters from `best_val_ckpt`; it does not select the EMA parameters.

## Tests

```bash
uv run --no-sync pytest
```

Tests default to CPU execution, float64 support, and two logical CPU devices
for distributed-training checks.
