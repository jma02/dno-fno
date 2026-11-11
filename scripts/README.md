# Script entrypoints

## Training

The paper trainer is `train-jax-10m/1d_dno_fno_jax_ema_grad.py`.
It supports the CS-DNO model and an FNO baseline. The current local recipe is
[`launch_steep_stokes_retrain.sh`](launch_steep_stokes_retrain.sh):

```sh
CUDA_VISIBLE_DEVICES=0 STOP_AFTER_EPOCH=1 bash scripts/launch_steep_stokes_retrain.sh
```

It reads `outputs/paper_dataset_stokes_steep_20261104/arrays` and writes to
`outputs/c27_nested_b16_steep_stokes_20261105`. It uses gradient EMA, weight EMA,
the data and physics losses, and detached rollout supervision with M6 targets.

The launcher defaults to GPU 0 and stops after epoch 1. It automatically restores
`latest_ckpt` if present; set `STOP_AFTER_EPOCH` above the saved epoch to continue. Its
initial learning-rate schedule spans one epoch with peak `8e-5`, followed by an
`8e-6` continuation rate. The maximum is 60 epochs, with validation early-stopping
patience 5. These settings are fixed in the launcher.

For a fresh experiment, call the trainer with a new `--run_name`. Its defaults
are `--epochs 1 --lr 2e-5`; `--schedule_epochs` can set a separate schedule
horizon, and `--stop_after_epoch` limits execution without changing that schedule.
Use `--model cs_dno --norm scale` for CS-DNO or `--model fno` for the baseline.

```sh
uv run python train-jax-10m/1d_dno_fno_jax_ema_grad.py --help
```

Runs save `config.json`, `train_log.jsonl`, `summary.json`, `latest_ckpt/`, and
`best_val_ckpt/`. Once weight averaging starts, `weight_ema_ckpt/` holds the
latest averaged inference weights. `latest_ckpt/` includes the optimizer and
both EMA states; `best_val_ckpt/` contains the training state at the epoch
selected by validation loss. Use `--checkpoint weight_ema` for EMA rollouts in
`solver/evals/eval_suite.py`.

`uv run modal run scripts/modal_train.py::train ...` dispatches the same EMA
trainer to Modal. Upload arrays with `scripts/modal_train.py::upload_dataset`,
then pass the model dimensions and recipe options explicitly; `--trainer-args`
accepts additional trainer flags. The older C27 launch scripts do not describe
the current paper recipe.

## Dataset assembly

Generate the requested number of accepted simulations for each chosen family.
Generation uses `--seed` (default `2026072210`), not a train/validation/test split:

```sh
uv run python scripts/generate_paper_dataset.py --family stokes \
  --num-simulations 100 --batch-size 32 \
  --output-root outputs/paper_dataset/generated
```

The count above is just a small example; choose each family's count explicitly.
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
uv run python scripts/build_paper_dataset.py \
  --input-root outputs/paper_dataset/generated \
  --output-root outputs/paper_dataset/arrays
```

Export to a new directory; existing arrays are not overwritten. Existing completed
batches can be exported again without rerunning simulations. Storage depends on
the chosen simulation counts and retained frames: the three float32 fields alone
need `12 × rows × grid_points` bytes.

Local and Modal training take the array directory as `--dataset`. Normalization
is fitted on training rows only, then reused for validation/test. Each epoch
shuffles all retained training rows together, without family reweighting or
one-frame-per-simulation sampling. Simulation counts and retained-frame counts
therefore determine each family's contribution to training.

## Evaluation

Compare two saved evaluation archives directly:

```sh
uv run python scripts/compare_paired_translation_errors.py \
  --baseline outputs/baseline/eval_suite/tanaka_trajs.npz \
  --candidate outputs/candidate/eval_suite/tanaka_trajs.npz \
  --output outputs/paired_translation_errors.json
```
