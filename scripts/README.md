# Script entrypoints

## FB384 dataset

Use the final generation batches for each family. The paper layout preserves
the original row order, simulation IDs and split assignments, including gaps
from rejected draws. It needs no intermediate dataset copies.

| Family | Accepted simulations | Seed | Batch size |
|---|---:|---|---:|
| Stokes | 921,600 per worker | 2026110400–2026110403 | 512 |
| Benjamin–Feir | 18,432 | 2026112106 | 128 |
| Tanaka, one-way / two-way | 3,686 / 29,492 | 2026120204 / 2026120203 | 128 |
| JONSWAP/TMA, one-way / two-way | 3,686 / 29,492 | 2026120202 / 2026120201 | 128 |

Build the batched CUDA solver with
`uv run --no-sync python scripts/classical_batched.py --build` on the
RTX 6000 Ada. Use `generate_paper_dataset.py --gpu` for each seed, with
`--solver-batch-size 128` for trajectories. Pass `--groups` in the order
of the family's parameter dictionary. For two-way Tanaka waves select
`main_m2_q1`, `main_m3_q1` and `main_m3_q2`. For two-way JONSWAP/TMA seas
select the groups ending in `__right_0p5`. Use the remaining groups for
the one-way runs. Give each run its own subdirectory under
`outputs/dataset_s004_20261202/generated`.

From the project root, assemble the 20,644,000 rows in a fresh directory.
The original trainer used normalization statistics from the 128-mode
training labels, so compute them before relabeling.

```bash
set -e
source_arrays=outputs/dataset_s004_20261202/arrays
fullband=outputs/dataset_s004_fullband_20261207/arrays
uv run --no-sync python -m scripts.build_paper_dataset --paper-layout \
  --input-root outputs/paper_dataset_stokes_steep_20261104/generated \
  --input-root outputs/kernel_dataset_20261121/generated/benjamin_feir \
  --input-root outputs/dataset_s004_20261202/generated \
  --output-root "$source_arrays"
PYTHONPATH=train-jax-10m uv run --no-sync python - "$source_arrays" <<'PY'
from pathlib import Path
import sys
from util import build_dataset_split_indices, load_dataset_arrays, load_or_compute_stats

root = Path(sys.argv[1])
arrays = load_dataset_arrays(root)
train, _, _ = build_dataset_split_indices(arrays)
load_or_compute_stats(root, arrays, indices=train)
PY
for shard in 0 1; do
  uv run --no-sync python scripts/relabel_fullband.py "$source_arrays" "$fullband" "$shard"
done
mv "$fullband/gxi.partial.npy" "$fullband/gxi.npy"
```

Both shards must finish before publishing the labels. Keep the source
arrays in place because the other full-band files are symlinks. The split
sizes are 16,544,920 training, 2,065,440 validation and 2,033,640 test rows.

## FB384 training and evaluation

Use a fresh run name. These overrides specify the ten-epoch schedule with
128-mode states and supervision through mode 384. The current trainer uses
projected inputs and double-precision analytic terms. The main test
panel uses the projected epoch-ten EMA. Earlier comparisons with
single-precision `G0` use the original checkpoint.

```bash
DATASET=outputs/dataset_s004_fullband_20261207/arrays RUN_NAME=fb384_rebuild \
  STOP_AFTER_EPOCH=10 bash scripts/train_paper.sh --epochs 10 --schedule_epochs 10 \
  --early_stopping_patience 0 --batch_size 48 --width 256 --cs_mult_hidden 320 \
  --cs_mult_layers 7 --cs_mult_residual --cs_fused_multiplier --cs_context_hidden 56 \
  --normuon --lr 0.000489 --muon_lr 0.0009863 --gradient_ema_decay 0.08239 \
  --weight_ema_decay 0.993 --weight_ema_start_fraction 0.8869 --data_k_max 384 \
  --label_k_max 384 --counter_propagating_weight 9.589 --phase_mechanism_weight 0.002756 \
  --translation_tangent_weight 1.132 --mode_balanced_weight 12.41 --rollout_training_weight 1.62
```

The original checkpoint and test archives are separate inputs to the
paper scores. `score_pointwise_test.py` scores stored test labels.
`test_panel_128.sh` excludes the earlier 32-case examples, and
`test_panel_1024.sh` adds 896 disjoint cases per family.
The [figure guide](../final-paper-plots-chenliu/README.md) lists the
required histories, timings and held-out comparisons.

Build the optimized solver before scoring. On RTX 6000 Ada, run
`uv run --no-sync python scripts/classical_optimized.py --build`.
The CUDA mix and head retain the activation rounding residuals.
To use an isolated library, set `DNO_CLASSICAL_LIBRARY` to the same
absolute output path for the build and the scoring processes.

To score a new EMA on the completed panel, run this for each of
`stokes`, `tanaka`, `benjamin_feir`, and `jonswap_tma`. This reuses the
M6 trajectories and M1–M5 histories. Each family's report and histories
are saved under the run in `test_panel_s004_1024_T200`, with the new
model keyed as `ema`. For the activation precision comparison, create a
separate directory once so that both sets of scores remain available.

```bash
run=outputs/fb384_projected/epoch10/activation_precision
mkdir "$run"
ln -s ../config.json ../weight_ema_ckpt "$run/"
for family in stokes tanaka benjamin_feir jonswap_tma; do
  CUDA_VISIBLE_DEVICES=0 uv run --no-sync python scripts/score_test_panel.py \
    --reference outputs/test_panel_s004_1024_T200 --family "$family" --ema-run "$run"
done
```

### Extending M6 to T=1000

For a remote worker, extract the last two saved frames of each T=200
reference on the source machine. Copy only the restart directory and
the solver environment to the worker.

```bash
panel=(--n-ics 1024 --reference-pad 2 --restart-dir outputs/restarts)
uv run --no-sync python scripts/eval_long_panel.py pack "${panel[@]}" --families benjamin_feir jonswap_tma
```

Assign each process one GPU and a disjoint half-open case range aligned
to 16 cases. For example, on ROCm with the image described below,

```bash
export ROCR_VISIBLE_DEVICES=0 JAX_PLATFORMS=rocm
panel=(--n-ics 1024 --reference-pad 2 --restart-dir outputs/restarts)
for stage in check reference; do
  python scripts/eval_long_panel.py "$stage" "${panel[@]}" --families benjamin_feir --cases 0 224 || exit 1
done
```

The check replays the final interval from 199.2 to 200. Reference
generation starts at the saved state at 200, uses 2× padding for M6
steps and 8× for saved Neumann data, and preserves existing blocks.
Return the completed files under
`outputs/test_panel_s004_1024_T1000/reference_pad2` to the source machine.
Run `score` there with `--n-ics 1024 --reference-pad 2` after both the
model and reference finish. The model stage requires the Ada kernel.

## Projected FB384 ablations

Run these queues on separate GPUs. Each arm starts from scratch with the
same seed and ten-epoch schedule as `outputs/fb384_projected/epoch10`.
The launcher requires a fresh directory per arm under
`outputs/fb384_projected/ablations_epoch10`.

```bash
bash scripts/ablate_fb384.sh 0 imp0 mb0 data
bash scripts/ablate_fb384.sh 1 cp1 ts0 roll0
```

`imp0`, `mb0`, `ts0` and `roll0` remove momentum, mode balancing,
translation speed and rollout supervision respectively. `data` removes
all four while retaining the two-way weight of 9.589. `cp1` keeps all
losses and gives one-way and two-way snapshots equal weight.
After full validation each EMA runs to T=200 on the tuning and original
test panels (32 per family each), 64 Tanaka cases and 64 shallow seas.
Compare relative L2 errors and rollout scores across arms. The composite
validation objective changes when losses are disabled.

### Eight AMD GPUs

The `plain` ablation replaces the four nested terms with four more
ordinary terms. It keeps 32 terms, batch size 48, eight rollout examples
and the ten-epoch schedule. ROCm uses the JAX implementation of the
multiplier networks. Build the image from tracked source only.

```bash
git archive HEAD pyproject.toml conftest.py solver models/dno-net models/fno-jax train-jax-10m scripts |
  docker build -t dno-rocm:fb384 -f scripts/rocm.Dockerfile -
gpu=(--device=/dev/kfd --device=/dev/dri --group-add=video --shm-size=16g)
docker run --rm "${gpu[@]}" dno-rocm:fb384
```

Check that JAX lists eight ROCm devices. Stage the full FB384 arrays
under `outputs/dataset_s004_fullband_20261207/arrays` with `rsync -aL`
to copy the contents of the source symlinks. Include the original
`stats.json`. Bind the output directory so checkpoints survive container exit.

```bash
docker run --rm "${gpu[@]}" -v "$PWD/outputs:/dno/outputs" dno-rocm:fb384 \
  bash scripts/ablate_fb384.sh rocm plain
```

The ROCm launcher stops after training. Copy
`outputs/fb384_projected/ablations_epoch10/plain` back before releasing an
ephemeral node. Score the epoch-10 EMA for both `plain` and the original
control with `JAX_DEFAULT_MATMUL_PRECISION=highest` and
`scripts/eval_jax_panel.py` on the same hardware. The optimized CUDA
scorer requires 28 ordinary and four nested terms.

## Launcher defaults

The paper trainer is `train-jax-10m/1d_dno_fno_jax_ema_grad.py`.
It supports CS-DNO and an FNO baseline. For a one-epoch example use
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

## Smaller datasets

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
For JONSWAP, `--batch-size` sets the pool for sorting by rollout length
and `--solver-batch-size` limits how many simulations run at once.
`build_paper_dataset.py` recursively reads `batch_*.npz` under each
`--input-root` (repeat to pool directories).
It uses every completed batch present, even before generation reaches its quota.
Without `--paper-layout`, whole accepted simulations get a global 80/10/10 train/validation/test split with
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
