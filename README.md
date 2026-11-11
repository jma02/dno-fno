# dno-fno

JAX FNO and CS-DNO surrogates for the 1D Dirichlet--Neumann operator.
Training requires an NVIDIA GPU.

The paper recipe uses `train-jax-10m/1d_dno_fno_jax_ema_grad.py` with gradient
and weight EMA. Its launcher reads
`outputs/paper_dataset_stokes_steep_20261104/arrays`.
See the [script guide](scripts/README.md) for training and dataset assembly.

## Setup

```bash
uv sync --python 3.11
```

## Train

The configured paper run uses a fixed output directory,
`outputs/c27_nested_b16_steep_stokes_20261105`. It automatically resumes from
`latest_ckpt` when that directory contains a checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 STOP_AFTER_EPOCH=1 bash scripts/launch_steep_stokes_retrain.sh
```

`STOP_AFTER_EPOCH` defaults to 1. Set it above the last saved epoch to continue;
the launcher uses a one-epoch learning-rate schedule followed by an `8e-6` continuation rate.
For a fresh experiment, use a new `--run_name` with the trainer. Its options are:

```bash
uv run python train-jax-10m/1d_dno_fno_jax_ema_grad.py --help
```

`--model cs_dno --norm scale` selects the CS-DNO model; `--model fno` selects
the FNO baseline. Fresh scratch experiments default to one epoch at `2e-5`.

## Outputs

Each run creates `outputs/<run_name>/` with:

- `config.json`
- `train_log.jsonl`
- `summary.json`
- `latest_ckpt/`
- `best_val_ckpt/`
- `weight_ema_ckpt/`, once weight averaging has started

`latest_ckpt/` holds model, optimizer, gradient-EMA, and weight-EMA state for
resumption. `best_val_ckpt/` holds the training state at the epoch selected by
validation loss. `weight_ema_ckpt/` holds the latest averaged inference weights;
select them with `--checkpoint weight_ema` in `solver/evals/eval_suite.py`.

## Split

The [dataset builder](scripts/build_paper_dataset.py) assigns whole simulations
to train/validation/test splits (80/10/10 by default). The trainer uses those
saved splits and fits normalization on training rows only. Test evaluation is
separate, through `solver/evals/eval_suite.py`.
