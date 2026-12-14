from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Iterator
from datetime import datetime
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any, cast

os.environ.setdefault("NCCL_P2P_LEVEL", "PHB")

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn
from flax.training import checkpoints
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import orbax.checkpoint as ocp
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
FNO_DIR = REPO_ROOT / "models" / "fno-jax"
DNO_DIR = REPO_ROOT / "models" / "dno-net"
for _d in (REPO_ROOT, FNO_DIR, DNO_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

from util import (  # noqa: E402
    FlatParams,
    StatsDict,
    assert_pytree_replicated,
    balanced_pair_indices,
    build_dataset_split_indices,
    device_prefetch,
    get_batches,
    load_dataset_arrays,
    load_or_compute_stats,
    make_normalizers,
    replicate_pytree_from_host,
)
from solver.solvers.dno_series_jax import build_grid  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402
from solver.gen_data.pipeline.dno_target import compute_dno_target  # noqa: E402
from solver.gen_data.pipeline.types import PhysicalFamilyId  # noqa: E402
from scripts.benchmark_surrogate_rhs import rollout_if_trial  # noqa: E402
from hadamard_shape_regularizer import compute_hadamard_loss  # noqa: E402
from translation_tangent_regularizer import compute_phase_mechanism_loss, compute_translation_tangent_loss  # noqa: E402
from mode_balanced_regularizer import compute_mode_balanced_loss  # noqa: E402

from dno_net_v2 import CraigSulemBlock, CraigSulemDNO, DepthAwareMultiplier, multiplier_features, spline_filters  # noqa: E402
from fno1d import FNO1d, MLP1d  # noqa: E402
from fused_multiplier import fused_multipliers, register as register_fused_multiplier  # noqa: E402
from checkpoint_util import (  # noqa: E402
    CheckpointMetadata, WeightEMATrainState, batched_muon, batched_soap, save_checkpoint, scale_by_neuron_norm,
    training_counter_values,
)


def subsample_family_indices(
    indices: np.ndarray, family_ids: np.ndarray, fraction: float, seed: int,
) -> np.ndarray:
    if fraction == 1.0:
        return indices
    rng = np.random.default_rng(seed)
    split_families = family_ids[indices]
    groups = (indices[split_families == family] for family in PhysicalFamilyId)
    return np.sort(np.concatenate([
        rng.choice(group, size=int(fraction * group.size), replace=False) for group in groups
    ]))


def build_parser() -> argparse.ArgumentParser:
    # Model, dataset, and optimizer options.
    parser = argparse.ArgumentParser(description="Train a 1D JAX neural DNO surrogate with gradient EMA.")
    parser.add_argument("--model", choices=("fno", "cs_dno", "mlp"), default="fno")
    parser.add_argument(
        "--cs_n_polys",
        type=int,
        default=3,
        help="Highest power of η used in the CS-DNO spatial features. "
        "n_polys=3 includes eta, eta^2, eta^3.",
    )
    parser.add_argument("--cs_surface_context_width", type=int, default=8,
                        help="Channels in the depth-conditioned Fourier surface encoder.")
    parser.add_argument("--cs_nested_blocks", type=int, default=0,
                        help="Replace the final N branch groups with learned nested surface/filter compositions.")
    parser.add_argument(
        "--cs_mult_hidden",
        type=int,
        default=32,
        help="Hidden size of the depth-aware Fourier-multiplier MLP.",
    )
    parser.add_argument("--cs_mult_layers", type=int, default=1,
                        help="Hidden layers of the depth-aware Fourier-multiplier MLP.")
    parser.add_argument("--cs_mult_residual", action="store_true",
                        help="Residual connections between the multiplier MLP's hidden layers.")
    parser.add_argument("--cs_mult_scaled_inputs", action="store_true",
                        help="Feed the multiplier MLP log1p(k), log h, tanh(kh) and log1p(k tanh(kh)), each of order one, "
                        "instead of raw k, h, tanh(kh) and k tanh(kh).")
    parser.add_argument("--cs_mult_depth_film", action="store_true",
                        help="Depth FiLM in the multiplier MLP: a log-h embedding scales and shifts every hidden "
                        "layer's pre-activation (zero-initialized).")
    parser.add_argument("--cs_depth_tables", action="store_true",
                        help="Replace the multiplier MLPs with 129 learned filter tables blended by cubic splines in log h.")
    parser.add_argument("--cs_g0_fp64", action=argparse.BooleanOptionalAction, default=CraigSulemDNO.g0_fp64,
                        help="Compute standalone G0(xi) in float64 by default, casting back before adding G1.")
    parser.add_argument("--cs_fused_multiplier", action="store_true",
                        help="Run the multiplier MLPs through the fused CUDA kernels in fused_multiplier.cu "
                        "(residual, width 320, 4 branches, no FiLM).")
    parser.add_argument("--cs_context_hidden", type=int, default=None,
                        help="Hidden size of the depth-conditioned context-filter MLP (once per depth at inference); defaults to --cs_surface_context_width.")
    parser.add_argument("--norm", choices=("minmax", "scale"), default="minmax")
    parser.add_argument(
        "--dataset",
        required=True,
        help="Dataset directory containing the saved .npy arrays.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--families", nargs="+", choices=tuple(f.name.lower() for f in PhysicalFamilyId),
                        help="Use every saved training/validation row from only these wave families.")
    parser.add_argument("--train_fraction", type=float, default=1.0,
                        help="Fixed seeded fraction of training rows retained per family.")
    parser.add_argument("--validation_fraction", type=float, default=1.0,
                        help="Fixed seeded fraction of validation rows retained per family; test rollouts are unchanged.")
    parser.add_argument("--modes", type=int, default=32)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--n_blocks", type=int, default=2)
    parser.add_argument("--latent", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--balanced_pairs", action="store_true",
                        help="Pair training frames by depth and balance each device batch by family, weight and depth.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Final epoch number; also the default schedule horizon. Completed epochs are not repeated.",
    )
    parser.add_argument("--schedule_epochs", type=int, default=0,
                        help="Initial LR schedule and weight-EMA start horizon, independent of final epoch; 0 uses --epochs.")
    parser.add_argument(
        "--stop_after_epoch", type=int, default=1,
        help="Stop after this epoch without shortening the learning-rate schedule; 0 runs all epochs.",
    )
    parser.add_argument("--rollout_training_weight", type=float, default=0.0,
                        help="Weight on all losses at detached M6-labelled rollout states; applied only on scheduled updates.")
    parser.add_argument("--rollout_training_start_epoch", type=int, default=60)
    parser.add_argument("--rollout_training_ramp_epochs", type=float, default=5.0,
                        help="Linear weight ramp duration in epochs; fractional values are allowed. 0 enables full weight immediately. Start 60 and ramp 5 reach full weight at the start of epoch 65.")
    parser.add_argument("--rollout_training_interval", type=int, default=16)
    parser.add_argument("--rollout_training_microbatch", type=int, default=8)
    parser.add_argument("--rollout_training_steps", type=int, default=10,
                        help="Number of GL2 steps at dt=0.01 used to generate each training endpoint.")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lr_continuation", type=float, default=0.0,
                        help="LR after the initial schedule: ramp from zero over --lr_warmup_steps, then hold constant.")
    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=0,
        help="Linear learning-rate warmup from zero before cosine decay. "
        "Useful when a zero-initialized residual sits on top of a strong "
        "analytic baseline. 0 disables warmup.",
    )
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument(
        "--gradient_ema_decay", type=float, default=0.9,
        help="Bias-corrected gradient EMA decay before AdamW; must be in [0, 1).",
    )
    parser.add_argument("--adam_b1", type=float, default=0.9,
                        help="AdamW first-moment decay after gradient EMA; must be in [0, 1).")
    parser.add_argument("--adam_b2", type=float, default=0.999,
                        help="AdamW second-moment decay after gradient EMA; must be in [0, 1).")
    parser.add_argument("--muon_lr", type=float, default=0.0,
                        help="Peak lr of Muon on the 2-D kernels (same schedule shape; AdamW keeps --lr on the "
                        "other parameters); 0 uses AdamW everywhere.")
    parser.add_argument("--normuon", action="store_true",
                        help="NorMuon: after Muon, normalize each output neuron by its running RMS, Frobenius norm kept.")
    parser.add_argument("--soap", action="store_true",
                        help="SOAP in place of Muon on the 2-D kernels (Adam in the Shampoo eigenbasis, refreshed every "
                        "10 updates), each update rescaled to Muon's norm so --muon_lr keeps its meaning.")
    parser.add_argument("--weight_ema_decay", type=float, default=0.0,
                        help="Inference-only EMA of post-update parameters; 0 disables it.")
    parser.add_argument("--weight_ema_start_fraction", type=float, default=0.8,
                        help="Fraction of the initial schedule completed before weight averaging starts.")
    parser.add_argument("--early_stopping_patience", type=int, default=0)
    parser.add_argument("--output_root", default="outputs")
    parser.add_argument("--run_name", default=None)
    parser.add_argument("--data_k_max", type=float, default=128.0,
                        help="Physical-wavenumber cutoff for the target-relative data loss; full L2 metrics stay unfiltered.")
    parser.add_argument("--data_high_band_weight", type=float, default=1.0,
                        help="Weight on the data loss's modes above k = 128 (to --data_k_max), in its error and target norms.")
    parser.add_argument("--label_k_max", type=float, default=128.0,
                        help="Output band of the generated rollout labels; match the stored labels (384 for full-band data).")
    parser.add_argument("--metric_interval", type=int, default=16,
                        help="Copy metrics to the host every N training or validation batches.")
    parser.add_argument("--counter_propagating_weight", type=float, default=1.0,
                        help="Training data and mode-balanced loss weight of rows with waves moving both ways "
                        "(two-way JONSWAP/TMA seas, Tanaka crests moving both ways) relative to other rows; "
                        "the weights are rescaled to mean 1 over training rows. Validation stays unweighted.")
    parser.add_argument("--shallow_weight", type=float, default=1.0,
                        help="Extra weight of shallow-water JONSWAP/TMA rows (shallow__* groups), multiplying "
                        "--counter_propagating_weight; both are rescaled together to mean 1 over training rows.")
    # Additional losses; a zero weight disables each one.
    parser.add_argument("--phase_mechanism_weight", type=float, default=0.0,
                        help="Weight of the momentum-production loss on --phase_mechanism_families rows.")
    parser.add_argument("--phase_mechanism_families", nargs="+",
                        default=[f.name.lower() for f in PhysicalFamilyId],
                        choices=tuple(f.name.lower() for f in PhysicalFamilyId),
                        help="Families whose rows enter the momentum-production loss.")
    parser.add_argument(
        "--translation_tangent_weight",
        type=float,
        default=0.0,
        help="Weight of the localized translation-tangent error on --translation_tangent_families rows. "
        "Projects the DNO error onto eta_x in periodic windows and normalizes by sqrt(g*h).",
    )
    parser.add_argument("--translation_tangent_families", nargs="+", default=["tanaka"],
                        choices=tuple(f.name.lower() for f in PhysicalFamilyId),
                        help="Families whose rows enter the translation-tangent loss.")
    parser.add_argument("--translation_tangent_window", type=float, default=1.0,
                        help="Standard deviation of the translation-tangent Gaussian window, in units of depth.")
    parser.add_argument(
        "--mode_balanced_weight",
        type=float,
        default=0.0,
        help="Weight of the universal mode-balanced complex spectral loss.",
    )
    parser.add_argument(
        "--mode_balanced_warmup_steps",
        type=int,
        default=500,
        help="Linear ramp of mode_balanced_weight over this many optimizer steps.",
    )
    parser.add_argument(
        "--hadamard_weight",
        type=float,
        default=0.0,
        help="Weight of the randomized finite-secant DNO Hadamard shape-identity loss.",
    )
    parser.add_argument(
        "--hadamard_interval",
        type=int,
        default=4,
        help="Evaluate the Hadamard regularizer every this-many optimizer steps.",
    )
    parser.add_argument(
        "--val_hadamard_interval", type=int, default=16,
        help="Evaluate the sampled validation Hadamard diagnostic every N batches; 1 evaluates all.",
    )
    parser.add_argument(
        "--hadamard_microbatch",
        type=int,
        default=8,
        help="Global Hadamard microbatch size, split evenly across devices.",
    )
    parser.add_argument(
        "--hadamard_warmup_steps",
        type=int,
        default=500,
        help="Linear ramp of hadamard_weight from zero to its configured value.",
    )
    parser.add_argument(
        "--hadamard_flow_fraction",
        type=float,
        default=0.0,
        help="Fraction of the Hadamard microbatch probed along the model's own eta_t = G(eta)xi.",
    )
    parser.add_argument(
        "--hadamard_k_max",
        type=float,
        default=128.0,
        help="Band limit of the Hadamard probe and residual. The k <= 128 labels break the identity near 128 on JONSWAP.",
    )
    return parser


DepthFilters = tuple[jax.Array, jax.Array | None]


def pack_filter_rows(depth: np.ndarray, n_devices: int, h_clip_max: float | None) -> np.ndarray:
    shards = n_devices if depth.size % n_devices == 0 else 1
    local_batch = depth.size // shards
    if h_clip_max is not None and local_batch >= 16:
        clipped = np.minimum(depth.reshape(shards, local_batch), np.float32(np.log(h_clip_max)))
        groups = [np.unique(d, return_index=True, return_inverse=True)[1:] for d in clipped]
        slots = 3 * local_batch // 4
        if all(index.size <= slots for index, _ in groups):
            return np.stack([
                np.concatenate((np.pad(index, (0, slots - index.size)), inverse))
                for index, inverse in groups
            ]).astype(np.int32)
    return np.empty((shards, 0), dtype=np.int32)


def depth_filters(
    model: CraigSulemDNO, params: dict[str, Any], depth: jax.Array, nx: int, *, fused: bool = False,
    valid_depths: jax.Array | None = None,
) -> DepthFilters:
    if model.depth_tables:
        bank = spline_filters(params["depth_tables"], depth, model.h_clip_max)
        shared = model.n_blocks * model.latent
        return bank[..., :shared], bank[..., shared:] if model.nested_blocks else None
    log_depth = jnp.minimum(depth, jnp.log(model.h_clip_max))
    n_freq = nx // 2 + 1
    if fused:
        features = multiplier_features(log_depth, n_freq, model.domain_length, model.mult_scaled_inputs)
        mlps = ([params[f"cs_block_{i}"]["m_shared"] for i in range(model.n_blocks)]
                + [params[f"cs_block_{i}"]["m_inner"] for i in range(model.n_blocks - model.nested_blocks, model.n_blocks)])
        stacked = fused_multipliers(mlps, features.reshape(-1, features.shape[-1]).astype(jnp.float32),
                                    None if valid_depths is None else valid_depths * n_freq)
        stacked = stacked.reshape(*features.shape[:2], -1)
        shared = model.n_blocks * model.latent
        return stacked[..., :shared], stacked[..., shared:] if model.nested_blocks else None
    multiplier = DepthAwareMultiplier(
        model.latent, model.domain_length, model.h_clip_max, model.mult_hidden, model.mult_layers,
        model.mult_residual, model.mult_scaled_inputs, model.mult_depth_film,
    )

    def filters(name: str, start: int) -> jax.Array:
        return jnp.concatenate([
            cast(jax.Array, multiplier.apply({"params": params[f"cs_block_{i}"][name]}, log_depth, n_freq))
            for i in range(start, model.n_blocks)
        ], axis=-1)

    return (filters("m_shared", 0),
            filters("m_inner", model.n_blocks - model.nested_blocks) if model.nested_blocks else None)


def batch_depth_filters(
    model: CraigSulemDNO | FNO1d | MLP1d, params: FlatParams, depth: jax.Array, nx: int, filter_rows: jax.Array,
    *, fused: bool,
) -> DepthFilters | None:
    if not isinstance(model, CraigSulemDNO):
        return None
    if not filter_rows.shape[-1]:
        return depth_filters(model, params, depth, nx, fused=fused)
    # Each shard carries its representative row IDs followed by a lookup in original batch order.
    rows = filter_rows[0]
    representatives, inverse = rows[:-depth.shape[0]], rows[-depth.shape[0]:]
    filters = depth_filters(model, params, depth[representatives], nx, fused=fused, valid_depths=jnp.max(inverse) + 1)
    return jax.tree.map(lambda x: x[inverse], filters)


def build_apply_model(
    model: CraigSulemDNO | FNO1d | MLP1d, fused_multiplier: bool = False,
) -> Callable[..., Any]:
    def apply_model(variables: dict[str, Any], inputs: jax.Array, depth: jax.Array,
                    *, return_baseline: bool = False, prepared_filters: DepthFilters | None = None) -> Any:
        if isinstance(model, MLP1d):
            return model.apply(variables, inputs, depth, return_baseline=return_baseline)
        if not isinstance(model, CraigSulemDNO):
            prediction = cast(jax.Array, model.apply(variables, inputs, depth))
            return (prediction, jnp.zeros_like(prediction)) if return_baseline else prediction
        nx = inputs.shape[1]
        filters, inner_filters = (
            depth_filters(model, variables["params"], depth, nx, fused=fused_multiplier)
            if prepared_filters is None else prepared_filters
        )

        # Pack all branch groups into the last block's transforms.
        def intercept(next_fun: Any, call_args: tuple[Any, ...], call_kwargs: dict[str, Any],
                      context: nn.module.InterceptorContext) -> Any:
            if isinstance(context.module, CraigSulemBlock) and context.method_name == "__call__":
                eta_features, xi_phys, _ = call_args
                if context.module.name != f"cs_block_{model.n_blocks - 1}":
                    return jnp.zeros_like(xi_phys)
                groups = [variables["params"][f"cs_block_{i}"] for i in range(model.n_blocks)]
                ordinary_groups = model.n_blocks - model.nested_blocks
                ordinary_branches = ordinary_groups * model.latent
                head_kernels = [group["phi_proj"]["kernel"] for group in groups[:ordinary_groups]]
                weights = (eta_features @ jnp.concatenate(head_kernels, axis=-1)
                           if ordinary_groups else jnp.zeros((*eta_features.shape[:2], 0), dtype=eta_features.dtype))
                xi_hat = jnp.fft.rfft(xi_phys, axis=-1, norm="forward")
                filtered = jnp.fft.irfft(filters * xi_hat[..., None], n=nx, axis=1, norm="forward")
                weighted = weights * filtered[..., :ordinary_branches]
                if inner_filters is not None:
                    nested_eta = call_kwargs["eta_norm"][..., None]
                    inner = jnp.fft.irfft(
                        inner_filters * jnp.fft.rfft(nested_eta * filtered[..., ordinary_branches:], axis=1, norm="forward"),
                        n=nx, axis=1, norm="forward",
                    )
                    gains = jnp.concatenate([group["gamma"] for group in groups[ordinary_groups:]])
                    weighted = jnp.concatenate((weighted, nested_eta * inner * gains), axis=-1)
                weighted_hat = jnp.fft.rfft(weighted, axis=1, norm="forward")
                correction_hat = jnp.sum(filters * weighted_hat, axis=-1)
                return jnp.fft.irfft(correction_hat, n=nx, axis=-1, norm="forward")
            return next_fun(*call_args, **call_kwargs)

        with nn.intercept_methods(intercept):
            return model.apply(variables, inputs, depth, return_baseline=return_baseline)

    return apply_model


def build_loss_functions(
    args: argparse.Namespace, apply_model: Callable[..., Any],
    nx: int, domain_length: float, stats: StatsDict, training_dtype: Any, n_devices: int,
    *, cs_model: CraigSulemDNO | None = None,
) -> tuple[Callable[..., Any], Callable[..., jax.Array]]:
    norm_inputs_jax, norm_targets_jax, denorm_targets_jax = make_normalizers(
        stats, args.norm, dtype=np.dtype(training_dtype),
    )

    log_h_max = float(np.log(5.0))
    hadamard_microbatch_local = args.hadamard_microbatch // n_devices
    _, _k_grid = build_grid(nx, domain_length)
    k_grid_jax = jnp.asarray(_k_grid, dtype=training_dtype)
    k_rfft_jax = jnp.abs(k_grid_jax[: nx // 2 + 1])
    norm_dtype = jax.dtypes.canonicalize_dtype(jnp.complex128)

    def compute_loss_components(
        current_params: FlatParams,
        eta: jax.Array,
        xi: jax.Array,
        gxi: jax.Array,
        batch_depth: jax.Array,
        family: jax.Array,
        *,
        row_weight: jax.Array | None = None,
        prepared_filters: DepthFilters | None = None,
        collect_family_metrics: bool = False,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, tuple[jax.Array, ...]]:
        eta, xi, gxi, batch_depth = map(training_dtype, (eta, xi, gxi, batch_depth))
        batch_targets = norm_targets_jax(gxi)
        predict = apply_model if prepared_filters is None else partial(apply_model, prepared_filters=prepared_filters)
        predictions, baseline = predict(
            {"params": current_params}, norm_inputs_jax(eta, xi), batch_depth, return_baseline=True,
        )
        pred_hat = jnp.fft.rfft(predictions, axis=1)
        target_hat = jnp.fft.rfft(batch_targets, axis=1)
        error_hat = (pred_hat - target_hat).astype(norm_dtype)
        target_hat_wide = target_hat.astype(norm_dtype)
        squared_error = jnp.sum(jnp.abs(error_hat) ** 2, axis=(1, 2))
        zero_error = squared_error == 0.0
        error_norm = jnp.where(zero_error, 0.0, jnp.sqrt(jnp.where(zero_error, 1.0, squared_error)))
        target_norm = jnp.sqrt(jnp.maximum(
            jnp.sum(jnp.abs(target_hat_wide) ** 2, axis=(1, 2)), 1e-12,
        ))
        # The data loss is target-relative on |k| <= data_k_max; the full L2 metrics stay unfiltered.
        data_mask = (k_rfft_jax <= args.data_k_max)[None, :, None]
        band_weight = (1.0 + (args.data_high_band_weight - 1.0) * (k_rfft_jax > 128.0))[None, :, None]
        data_squared_error = jnp.sum(jnp.abs(jnp.where(
            data_mask, error_hat, 0.0,
        ) * band_weight) ** 2, axis=(1, 2))
        data_zero_error = data_squared_error == 0.0
        data_error_norm = jnp.where(data_zero_error, 0.0, jnp.sqrt(jnp.where(data_zero_error, 1.0, data_squared_error)))
        data_target_norm = jnp.sqrt(jnp.maximum(jnp.sum(jnp.abs(jnp.where(
            data_mask, target_hat_wide, 0.0,
        ) * band_weight) ** 2, axis=(1, 2)), 1e-12))
        per_row_data_loss = data_error_norm / jax.lax.stop_gradient(data_target_norm)
        data_loss = jnp.mean(per_row_data_loss if row_weight is None else row_weight * per_row_data_loss)
        relative_error = error_norm / target_norm
        full_l2_loss = jnp.mean(relative_error)
        family_metrics: tuple[jax.Array, ...] = ()
        if collect_family_metrics:
            baseline_hat = jnp.fft.rfft(baseline, axis=1)
            residual_squared = jnp.sum(
                jnp.abs((target_hat - baseline_hat).astype(norm_dtype)) ** 2, axis=(1, 2),
            )
            residual_denominator = jnp.sqrt(residual_squared + (1e-6 * target_norm) ** 2)
            row_metrics = jnp.stack((
                jnp.ones_like(error_norm), relative_error,
                error_norm / residual_denominator, squared_error < residual_squared,
                per_row_data_loss,
            ))
            # Masked means, not means of each shard's family means: pmean remains exact.
            family_metrics = tuple(
                value for family_id in PhysicalFamilyId
                for value in jnp.mean(jnp.where(family == family_id, row_metrics, 0.0), axis=1)
            )
        # Data fit uses normalized Gxi; the physics losses below use physical fields.
        h_phys = jnp.exp(jnp.minimum(batch_depth[:, 0], log_h_max))
        gxi_prediction = denorm_targets_jax(predictions)[..., 0]
        full_batch_size = eta.shape[0]
        mode_loss = jnp.float32(0.0)
        if args.mode_balanced_weight > 0.0:
            mode_loss = compute_mode_balanced_loss(
                eta=eta,
                gxi_prediction=gxi_prediction,
                gxi_target=denorm_targets_jax(batch_targets)[..., 0],
                depth=h_phys,
                k_rfft=k_rfft_jax,
                sample_weight=row_weight,
            )
        tangent_loss = jnp.float32(0.0)
        local_selected = jnp.float32(0.0)
        if args.translation_tangent_weight > 0.0:
            tangent_mask = jnp.isin(family, jnp.array([
                int(PhysicalFamilyId[name.upper()]) for name in args.translation_tangent_families
            ]))
            tangent_loss, local_selected = compute_translation_tangent_loss(
                eta, gxi_prediction, gxi, h_phys, k_grid_jax,
                sample_mask=tangent_mask, smoothing_scale=args.translation_tangent_window,
            )
            # Weight each GPU's contribution by its number of selected nonflat samples.
            global_selected = jax.lax.psum(local_selected, axis_name="batch")
            device_count = jax.lax.psum(jnp.float32(1.0), axis_name="batch")
            shard_weight = (
                device_count
                * local_selected
                / jnp.maximum(global_selected, jnp.float32(1.0))
            )
            tangent_loss = tangent_loss * shard_weight
        mechanism_loss = jnp.float32(0.0)
        if args.phase_mechanism_weight > 0.0:
            families = {PhysicalFamilyId[name.upper()] for name in args.phase_mechanism_families}
            mask = None if families == set(PhysicalFamilyId) else jnp.isin(family, jnp.array(sorted(families)))
            mechanism_loss, mechanism_count = compute_phase_mechanism_loss(
                eta, xi, gxi_prediction, gxi, k_grid_jax, horizon=200.0,
                sample_mask=mask,
            )
            mechanism_loss *= mechanism_count / full_batch_size
        return data_loss, mode_loss, tangent_loss, mechanism_loss, local_selected / full_batch_size, full_l2_loss, family_metrics

    def hadamard_loss_on_subset(
        rng: jax.Array,
        current_params: FlatParams,
        eta: jax.Array,
        xi: jax.Array,
        batch_depth: jax.Array,
    ) -> jax.Array:
        rng_perm, rng_probe = jax.random.split(rng)
        sample_indices = jax.random.permutation(rng_perm, eta.shape[0])[
            :hadamard_microbatch_local
        ]
        depth = batch_depth.astype(training_dtype)[sample_indices]
        # All three applications share depth, so their filter gradients can be summed before the multiplier backward pass.
        hadamard_apply = apply_model if cs_model is None else partial(
            apply_model, prepared_filters=depth_filters(cs_model, current_params, depth, nx,
                                                        fused=args.cs_fused_multiplier),
        )
        return compute_hadamard_loss(
            rng=rng_probe,
            apply_fn=hadamard_apply,
            model_params=current_params,
            eta_phys=eta.astype(training_dtype)[sample_indices],
            xi_phys=xi.astype(training_dtype)[sample_indices],
            # The analytic baseline uses FP64 depth. The learned filters above use training precision.
            batch_depth_local=depth.astype(jnp.float64) if cs_model is not None else depth,
            norm_inputs_fn=norm_inputs_jax,
            denorm_targets_fn=denorm_targets_jax,
            k=k_grid_jax,
            dtype=jnp.float64,
            flow_fraction=args.hadamard_flow_fraction,
            k_max=args.hadamard_k_max,
        )

    return compute_loss_components, hadamard_loss_on_subset


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.cs_context_hidden = args.cs_context_hidden or args.cs_surface_context_width
    schedule_epochs = args.schedule_epochs or args.epochs
    if args.model in ("cs_dno", "mlp") and args.norm != "scale":
        parser.error("CS residual normalization requires --norm scale")
    if args.cs_depth_tables and (args.model != "cs_dno" or args.cs_fused_multiplier):
        parser.error("--cs_depth_tables requires cs_dno without --cs_fused_multiplier")
    start_time = perf_counter()

    training_dtype = jnp.float32

    backend = jax.default_backend()
    if backend not in ("gpu", "tpu"):
        raise RuntimeError(f"JAX GPU or TPU backend is required. Found {backend!r}.")
    if backend == "tpu":
        if jax.process_count() != 1:
            parser.error("TPU training supports a single host")
        if args.model != "fno" or args.hadamard_weight > 0 or args.rollout_training_weight > 0:
            parser.error("TPU training supports FNO without the float64 Hadamard or rollout losses. "
                         "Use a GPU for the G0+G1 models and the full paper recipe.")
    if args.cs_fused_multiplier:
        if (backend != "gpu" or args.model != "cs_dno" or not args.cs_mult_residual or args.cs_mult_depth_film
                or args.cs_mult_hidden != 320 or args.latent != 4 or args.cs_mult_layers < 2):
            parser.error("--cs_fused_multiplier needs a GPU, cs_dno, --cs_mult_residual without FiLM, "
                         "--cs_mult_hidden 320, --latent 4 and --cs_mult_layers >= 2")
        register_fused_multiplier()
    # Full-precision matmuls on every backend: by the end of an epoch TF32 rounding in the network is as large as the
    # data residual, and the TF32 gradient decorrelates from the exact one (experiments-2026-12-05.md, 00:10).
    jax.config.update("jax_default_matmul_precision", "highest")
    jax.config.update("jax_enable_x64", backend != "tpu")
    devices = jax.local_devices()
    n_devices = len(devices)
    if args.balanced_pairs and (args.model != "cs_dno" or args.batch_size % (2 * n_devices)):
        parser.error("--balanced_pairs requires cs_dno and an even batch size per device")
    if args.rollout_training_weight > 0 and args.rollout_training_microbatch % n_devices:
        parser.error("--rollout_training_microbatch must be divisible by the device count")
    if args.batch_size % n_devices != 0:
        raise ValueError(
            f"batch_size {args.batch_size} must be divisible by device count {n_devices}"
        )
    if args.hadamard_weight > 0.0 and args.hadamard_microbatch % n_devices != 0:
        raise ValueError(
            f"hadamard_microbatch {args.hadamard_microbatch} must be divisible by "
            f"device count {n_devices}"
        )
    mesh = Mesh(np.array(devices), axis_names=("batch",))
    data_sharding = NamedSharding(mesh, P("batch"))
    replicated = NamedSharding(mesh, P())

    dataset_path = Path(args.dataset).expanduser().resolve()
    outputs_dir = REPO_ROOT / args.output_root
    run_name = args.run_name or datetime.now().strftime("fno_jax_10m_%Y%m%d_%H%M%S")
    run_dir = outputs_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Use the saved simulation splits and fit normalization on training samples only.
    dataset = load_dataset_arrays(dataset_path)
    family_ids = np.load(dataset_path / "family_id.npy", mmap_mode="r")
    nx = int(dataset["x"].shape[0])
    train_indices, val_indices, _ = build_dataset_split_indices(dataset)
    if args.families:
        selected_families = [PhysicalFamilyId[name.upper()] for name in args.families]
        train_indices = train_indices[np.isin(family_ids[train_indices], selected_families)]
        val_indices = val_indices[np.isin(family_ids[val_indices], selected_families)]
    train_indices = subsample_family_indices(train_indices, family_ids, args.train_fraction, args.seed)
    val_indices = subsample_family_indices(val_indices, family_ids, args.validation_fraction, args.seed + 1)
    if not train_indices.size or not val_indices.size:
        parser.error("The selected fractions leave an empty training or validation split")
    stats = load_or_compute_stats(run_dir if args.families else dataset_path, dataset, indices=train_indices)
    row_weights = np.ones(family_ids.shape[0], dtype=np.float32)
    if args.counter_propagating_weight != 1.0 or args.shallow_weight != 1.0:
        # Both directions present: two-way JONSWAP/TMA groups and the Tanaka groups whose crests move both ways.
        group_ids = np.load(dataset_path / "parameter_group_id.npy", mmap_mode="r")
        counter, shallow = map(np.concatenate, zip(*(
            (np.char.endswith(chunk, "__right_0p5") | np.isin(chunk, ["main_m2_q1", "main_m3_q1", "main_m3_q2"]),
             np.char.startswith(chunk, "shallow__"))
            for chunk in (np.asarray(group_ids[start:start + (1 << 20)]) for start in range(0, group_ids.shape[0], 1 << 20))
        )))
        raw = np.where(counter, args.counter_propagating_weight, 1.0) * np.where(shallow, args.shallow_weight, 1.0)
        row_weights = (raw / raw[train_indices].mean()).astype(np.float32)
        print(f"Row weights: counter-propagating {np.mean(counter[train_indices]):.1%} of training rows at "
              f"{args.counter_propagating_weight:g}x, shallow {np.mean(shallow[train_indices]):.1%} at "
              f"{args.shallow_weight:g}x; rescaled weights {row_weights[train_indices].min():.4f} to "
              f"{row_weights[train_indices].max():.4f}")
    full_batches, remainder = divmod(train_indices.size, args.batch_size)
    train_steps_per_epoch = (
        full_batches + bool(remainder // n_devices) + bool(remainder % n_devices)
    )

    domain_length = float(dataset["domain_length"])
    # Physical-unit scaling for both models' analytic DNO terms, matched to norm=scale.
    feature_scale = np.asarray(
        cast(list[float], stats["feature_absmax"]), dtype=training_dtype
    )
    eta_scale, xi_scale = map(float, np.where(feature_scale > 0, feature_scale, 1.0))
    target_absmax = float(cast(float, stats["target_absmax"]))
    target_scale = target_absmax if target_absmax > 0 else 1.0
    if args.model == "cs_dno":
        # Fixed per-feature RMS scales from up to 65536 training rows. Independent RNG: fitting
        # training-only scales must not advance the batch shuffle.
        feature_rows = np.random.default_rng(0).choice(
            train_indices, size=min(65536, train_indices.size), replace=False,
        )
        feature_k = (2.0 * np.pi / domain_length) * np.arange(nx // 2 + 1)
        # First and second derivatives, half derivative, Hilbert transform.
        feature_symbols = (1j * feature_k, -feature_k**2, np.sqrt(feature_k), -1j * np.sign(feature_k))
        feature_energy = np.zeros(args.cs_n_polys + len(feature_symbols))
        for start in range(0, feature_rows.size, 256):
            rows = feature_rows[start:start + 256]
            eta_features = np.asarray(dataset["eta"][rows], dtype=np.float32) / np.float32(eta_scale)
            fields = [eta_features**p for p in range(1, args.cs_n_polys + 1)]
            eta_hat = np.fft.rfft(eta_features, axis=-1)
            fields.extend(np.fft.irfft(eta_hat * symbol, n=nx, axis=-1) for symbol in feature_symbols)
            feature_energy += np.array([
                np.sum(np.square(field, dtype=np.float64)) for field in fields
            ])
        feature_rms = np.sqrt(feature_energy / (feature_rows.size * nx))
        if not np.all(np.isfinite(feature_rms)):
            raise FloatingPointError("Non-finite training surface-feature RMS")
        feature_scales = np.maximum(feature_rms, 1e-12).tolist()
        args.cs_surface_feature_scales = feature_scales  # saved in config.json for loading
        print(f"Surface-feature RMS ({feature_rows.size} training rows): {feature_scales}")
        model = CraigSulemDNO(
            width=args.width,
            n_blocks=args.n_blocks,
            latent=args.latent,
            n_polys=args.cs_n_polys,
            surface_feature_scales=tuple(feature_scales),
            surface_context_width=args.cs_surface_context_width,
            nested_blocks=args.cs_nested_blocks,
            mult_hidden=args.cs_mult_hidden,
            mult_layers=args.cs_mult_layers,
            mult_residual=args.cs_mult_residual,
            mult_scaled_inputs=args.cs_mult_scaled_inputs,
            mult_depth_film=args.cs_mult_depth_film,
            depth_tables=args.cs_depth_tables,
            g0_fp64=args.cs_g0_fp64,
            context_hidden=args.cs_context_hidden,
            domain_length=domain_length,
            xi_scale=xi_scale,
            eta_scale=eta_scale,
            target_scale=target_scale,
        )
    elif args.model == "mlp":
        model = MLP1d(width=args.width, n_blocks=args.n_blocks, domain_length=domain_length,
                      eta_scale=eta_scale, xi_scale=xi_scale, target_scale=target_scale)
    else:
        model = FNO1d(
            modes=args.modes,
            width=args.width,
            n_blocks=args.n_blocks,
            domain_length=domain_length,
            xi_scale=xi_scale,
            target_scale=target_scale,
        )
    with jax.default_device(devices[0]):
        params = model.init(
            jax.random.PRNGKey(args.seed),
            jnp.zeros((1, nx, 2), dtype=training_dtype),
            jnp.zeros((1, 1), dtype=training_dtype),
        )["params"]

    apply_model = build_apply_model(model, args.cs_fused_multiplier)

    schedule_steps = schedule_epochs * train_steps_per_epoch
    if args.lr_warmup_steps > 0:
        lr_schedule = optax.warmup_cosine_decay_schedule(
            init_value=0.0,
            peak_value=args.lr,
            warmup_steps=args.lr_warmup_steps,
            decay_steps=schedule_steps,
            end_value=0.0,
        )
    else:
        lr_schedule = optax.cosine_decay_schedule(
            init_value=args.lr,
            decay_steps=schedule_steps,
        )
    if args.lr_continuation > 0:
        lr_schedule = optax.join_schedules(
            [lr_schedule,
             optax.warmup_constant_schedule(0.0, args.lr_continuation, args.lr_warmup_steps)
             if args.lr_warmup_steps > 0 else optax.constant_schedule(args.lr_continuation)],
            boundaries=[schedule_steps],
        )
        print(f"LR continuation after update {schedule_steps}: "
              f"{args.lr_warmup_steps}-update ramp to {args.lr_continuation}, then constant")
    update = optax.adamw(learning_rate=lr_schedule, b1=args.adam_b1, b2=args.adam_b2, weight_decay=args.weight_decay)
    if args.muon_lr > 0:
        update = optax.partition(
            {"muon": optax.chain(batched_soap() if args.soap else batched_muon(),
                                 *([scale_by_neuron_norm()] if args.normuon else []),
                                 optax.scale_by_learning_rate(lambda step: lr_schedule(step) * args.muon_lr / args.lr)),
             "adamw": update},
            lambda tree: jax.tree.map(lambda x: "muon" if x.ndim == 2 else "adamw", tree),
        )
        print(f"{'SOAP' if args.soap else 'NorMuon' if args.normuon else 'Muon'} on 2-D kernels: peak lr {args.muon_lr}")
    optimizer = optax.chain(optax.ema(args.gradient_ema_decay, debias=True), update)
    print(f"gradient EMA before AdamW: decay={args.gradient_ema_decay}, debias=True; "
          f"AdamW b1={args.adam_b1}, b2={args.adam_b2}")

    training_state = WeightEMATrainState.create(
        apply_fn=apply_model, params=params, tx=optimizer,
        weight_ema_params=params if args.weight_ema_decay > 0.0 else None,
        weight_ema_decay=args.weight_ema_decay,
        weight_ema_start_step=int(schedule_steps * args.weight_ema_start_fraction),
    )
    if args.weight_ema_decay > 0.0:
        print(f"inference-only weight EMA: decay={args.weight_ema_decay}, "
              f"starts after update {training_state.weight_ema_start_step}")

    training_state = replicate_pytree_from_host(training_state, replicated)
    checkpoint_async_manager = checkpoints.AsyncManager(max_workers=1)

    # Save the resolved settings and dataset sizes alongside the checkpoints.
    config_payload: dict[str, object] = {
        **vars(args),
        "run_name": run_name,
        "device": backend,
        "device_count": n_devices,
        "param_count": sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)),
        "train_examples": int(train_indices.shape[0]),
        "val_examples": int(val_indices.shape[0]),
        "domain_length": domain_length,
        "xi_scale": xi_scale,
        "eta_scale": eta_scale,
        "target_scale": target_scale,
    }
    with open(run_dir / "config.json", "w", encoding="utf-8") as handle:
        json.dump(config_payload, handle, indent=2)

    norm_inputs_jax, _, denorm_targets_jax = make_normalizers(
        stats, args.norm, dtype=np.dtype(training_dtype),
    )
    compute_loss_components, hadamard_loss_on_subset = build_loss_functions(
        args, apply_model, nx, domain_length, stats, training_dtype, n_devices,
        cs_model=model if isinstance(model, CraigSulemDNO) else None,
    )

    def train_step(
        current_state: WeightEMATrainState,
        rng_key: jax.Array,
        eta: jax.Array,
        xi: jax.Array,
        gxi: jax.Array,
        batch_depth: jax.Array,
        family: jax.Array,
        row_weight: jax.Array,
        filter_rows: jax.Array,
        *,
        rollout_scheduled: bool,
        hadamard_scheduled: bool,
    ) -> tuple[WeightEMATrainState, jax.Array, dict[str, jax.Array]]:
        def compute_training_loss(
            current_params: FlatParams,
        ) -> tuple[jax.Array, dict[str, jax.Array]]:
            # Only the trajectory is detached. Both losses differentiate the same filter evaluation.
            filters = batch_depth_filters(model, current_params, training_dtype(batch_depth), nx, filter_rows,
                                          fused=args.cs_fused_multiplier)
            data_loss, mode_loss, tangent_loss, mechanism_loss, tangent_fraction, full_l2_loss, _ = compute_loss_components(
                current_params, eta, xi, gxi, batch_depth, family, row_weight=row_weight,
                prepared_filters=filters,
            )
            physics_loss = jnp.asarray(0.0, dtype=training_dtype)
            mode_weight = args.mode_balanced_weight * jnp.minimum(
                jnp.asarray(current_state.step, dtype=training_dtype)
                / max(args.mode_balanced_warmup_steps, 1),
                1.0,
            )
            metrics: dict[str, jax.Array] = {
                "train_l2_loss": full_l2_loss, "train_data_loss": data_loss,
            }
            if rollout_scheduled:
                n_rollout = min(args.rollout_training_microbatch // n_devices, eta.shape[0])
                rollout_depth = batch_depth[:n_rollout]
                source_fields = (eta[:n_rollout], xi[:n_rollout], gxi[:n_rollout])
                rollout_filters = jax.tree.map(lambda x: x[:n_rollout], filters)
                frozen_params = jax.tree.map(jax.lax.stop_gradient, current_params)
                frozen_filters = jax.tree.map(jax.lax.stop_gradient, rollout_filters)
                depth = jnp.exp(rollout_depth.astype(jnp.float64))

                def predict_frozen(eta_phys: jax.Array, xi_phys: jax.Array) -> jax.Array:
                    prediction = apply_model(
                        {"params": frozen_params},
                        norm_inputs_jax(training_dtype(eta_phys), training_dtype(xi_phys)),
                        training_dtype(rollout_depth), prepared_filters=frozen_filters,
                    )
                    physical = denorm_targets_jax(prediction)[..., 0].astype(jnp.float64)
                    return physical - jnp.mean(physical, axis=-1, keepdims=True)

                trajectory = rollout_if_trial(
                    ti.State(*map(lambda value: jax.lax.stop_gradient(value.astype(jnp.float64)), source_fields[:2])),
                    jnp.array([0.0, 0.01 * args.rollout_training_steps], dtype=jnp.float64),
                    params=ti.make_solver_params(
                        nx, domain_length, depth,
                        filter_fraction=min(1.0, 128.0 * domain_length / (jnp.pi * nx)),
                    ),
                    predict_gxi=predict_frozen, substeps=args.rollout_training_steps,
                    carry_spectral=True, half_spectrum=True, local_if=True,
                )
                eta_new, xi_new = map(jax.lax.stop_gradient, (trajectory["eta"][-1], trajectory["xi"][-1]))
                valid = jnp.all(jnp.isfinite(eta_new) & jnp.isfinite(xi_new) & (eta_new + depth > 0), axis=-1)
                # Invalid endpoints are sanitized before M6 and fall back to original supervised rows.
                eta_new, xi_new, target_new = compute_dno_target(
                    jnp.where(valid[:, None], eta_new, source_fields[0]),
                    jnp.where(valid[:, None], xi_new, source_fields[1]), depth,
                    # Pad 8 as the stored labels: pad 2 misses up to 17% of the band above 128 on some rows.
                    nx=nx, length=domain_length, dno_order=6, pad_factor=8,
                    maximum_wavenumber=128.0, project_output=False,
                )
                # Inputs stay on |k| <= 128; the label keeps the operator's output up to --label_k_max.
                label_k = jnp.arange(nx // 2 + 1) * (2.0 * jnp.pi / domain_length)
                target_new = jnp.fft.irfft(jnp.where(
                    (label_k > 0) & (label_k <= args.label_k_max),
                    jnp.fft.rfft(target_new, axis=-1), 0.0), nx, axis=-1)
                generated_fields = tuple(
                    generated.astype(original.dtype)
                    for generated, original in zip((eta_new, xi_new, target_new), source_fields)
                )
                valid &= jnp.all(jnp.isfinite(jnp.stack(generated_fields)), axis=(0, 2))
                valid &= jnp.all(eta_new + depth > 0, axis=-1)
                eta_sub, xi_sub, target_sub = (
                    jax.lax.stop_gradient(jnp.where(valid[:, None], generated, original))
                    for generated, original in zip(generated_fields, source_fields)
                )
                valid_fraction = jnp.mean(valid.astype(jnp.float32))
                rollout_loss, rollout_mode_loss, rollout_tangent_loss, rollout_mechanism_loss = map(
                    jnp.float64, compute_loss_components(
                        current_params, eta_sub, xi_sub, target_sub, rollout_depth, family[:n_rollout],
                        row_weight=row_weight[:n_rollout], prepared_filters=rollout_filters,
                    )[:4],
                )
            else:
                valid_fraction = jnp.float32(0.0)
                rollout_loss = rollout_mode_loss = rollout_tangent_loss = rollout_mechanism_loss = jnp.float64(0.0)
            if args.rollout_training_weight > 0:
                rollout_weight = args.rollout_training_weight * (
                    jnp.clip(
                        (current_state.step - (args.rollout_training_start_epoch - 1) * train_steps_per_epoch)
                        / (args.rollout_training_ramp_epochs * train_steps_per_epoch), 0.0, 1.0,
                    ) if args.rollout_training_ramp_epochs > 0 else 1.0
                )
                data_loss += rollout_weight * rollout_loss
                physics_loss += rollout_weight * (
                    mode_weight * rollout_mode_loss
                    + args.translation_tangent_weight * rollout_tangent_loss
                    + args.phase_mechanism_weight * rollout_mechanism_loss
                )
                metrics.update(
                    rollout_data_loss=rollout_loss, rollout_valid_fraction=valid_fraction,
                    rollout_mode_balanced_loss=rollout_mode_loss,
                    rollout_translation_tangent_loss=rollout_tangent_loss,
                    rollout_phase_mechanism_loss=rollout_mechanism_loss,
                    rollout_active=jnp.float32(rollout_scheduled), rollout_weight=rollout_weight * rollout_scheduled,
                )
            if args.mode_balanced_weight > 0.0:
                physics_loss += mode_weight * mode_loss
                metrics["mode_balanced_loss"] = mode_loss
            if args.translation_tangent_weight > 0.0:
                physics_loss += args.translation_tangent_weight * tangent_loss
                metrics["translation_tangent_loss"] = tangent_loss
                metrics["translation_tangent_fraction"] = tangent_fraction
            if args.phase_mechanism_weight > 0.0:
                physics_loss += args.phase_mechanism_weight * mechanism_loss
                metrics["phase_mechanism_loss"] = mechanism_loss
            if args.hadamard_weight > 0.0:
                # Evaluate Hadamard on a small random subset, only on scheduled steps.
                rng_hadamard = jax.random.fold_in(
                    jax.random.fold_in(rng_key, jax.lax.axis_index("batch") * 53 + 127),
                    current_state.step,
                )
                hadamard_loss = jax.lax.cond(
                    hadamard_scheduled,
                    lambda rng: hadamard_loss_on_subset(rng, current_params, eta, xi, batch_depth),
                    lambda _: jnp.float64(0.0),
                    rng_hadamard,
                )
                hadamard_weight = args.hadamard_weight * jnp.minimum(
                    jnp.asarray(current_state.step, dtype=jnp.float64)
                    / max(args.hadamard_warmup_steps, 1),
                    1.0,
                )
                physics_loss += training_dtype(hadamard_weight * hadamard_loss)
                metrics.update(
                    hadamard_active=training_dtype(hadamard_scheduled),
                    hadamard_loss=training_dtype(hadamard_loss),
                )

            return data_loss + physics_loss, metrics

        # Differentiate the total loss, average gradients across GPUs, then update weights.
        (loss_value, metrics), grads = jax.value_and_grad(
            compute_training_loss, has_aux=True
        )(current_state.params)
        grads = jax.lax.pmean(grads, axis_name="batch")
        loss_value = jax.lax.pmean(loss_value, axis_name="batch")
        metrics = jax.lax.pmean(metrics, axis_name="batch")
        next_state = current_state.apply_gradients(grads=grads)
        return next_state, loss_value, metrics

    # Split divisible batches across GPUs; replicate tiny remainder batches instead.
    train_steps = {
        (partition, rollout_scheduled, hadamard_scheduled): jax.jit(
            shard_map(
                partial(train_step, rollout_scheduled=rollout_scheduled, hadamard_scheduled=hadamard_scheduled),
                mesh=mesh,
                in_specs=(P(), P(), partition, partition, partition, partition, partition, partition, partition),
                out_specs=(P(), P(), P()),
                check_rep=False,
            )
        )
        for partition in (P("batch"), P())
        for rollout_scheduled in (False, True)
        for hadamard_scheduled in (False, True)
    }

    # Validation uses fixed Hadamard samples/probes and takes no parameter gradients.
    def eval_step(
        current_params: FlatParams,
        rng_key: jax.Array,
        batch_index: jax.Array,
        eta: jax.Array,
        xi: jax.Array,
        gxi: jax.Array,
        batch_depth: jax.Array,
        family: jax.Array,
        filter_rows: jax.Array,
        *,
        run_hadamard: bool,
    ) -> jax.Array:
        hadamard_loss = jnp.float32(0.0)
        if args.hadamard_weight > 0.0 and run_hadamard:
            hadamard_loss = training_dtype(hadamard_loss_on_subset(
                jax.random.fold_in(jax.random.fold_in(rng_key, batch_index), jax.lax.axis_index("batch")),
                current_params, eta, xi, batch_depth,
            ))
        filters = batch_depth_filters(model, current_params, training_dtype(batch_depth), nx, filter_rows,
                                      fused=args.cs_fused_multiplier)
        data_loss, mode_loss, tangent_loss, mechanism_loss, tangent_fraction, full_l2_loss, family_metrics = compute_loss_components(
            current_params, eta, xi, gxi, batch_depth, family, prepared_filters=filters, collect_family_metrics=True,
        )
        return jnp.stack(jax.lax.pmean(
            (data_loss, mode_loss, tangent_loss, hadamard_loss, tangent_fraction, full_l2_loss, mechanism_loss, *family_metrics),
            axis_name="batch",
        ))

    eval_steps = {
        (partition, run_hadamard): jax.jit(
            shard_map(
                partial(eval_step, run_hadamard=run_hadamard),
                mesh=mesh,
                in_specs=(P(), P(), P(), partition, partition, partition, partition, partition, partition),
                out_specs=P(),
                check_rep=False,
            )
        )
        for partition in (P("batch"), P())
        for run_hadamard in (False, True)
    }

    best_val_loss = float("inf")
    best_epoch = 0
    history: list[dict[str, float]] = []
    train_loss = float("inf")
    start_epoch = 1

    # Resume the last saved epoch, including optimizer state and metric history.
    latest_ckpt_dir = run_dir / "latest_ckpt"
    metadata_path = latest_ckpt_dir / "metadata.json"
    if metadata_path.exists():
        metadata: CheckpointMetadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        resume_epoch = metadata["epoch"]
        restore_target = {
            "params": training_state.params,
            "opt_state": training_state.opt_state,
            "step": int(training_state.step),
        }
        if args.weight_ema_decay > 0.0:
            restore_target["weight_ema_params"] = training_state.weight_ema_params
        restored = checkpoints.restore_checkpoint(
            ckpt_dir=latest_ckpt_dir,
            target=restore_target,
            step=resume_epoch,
            prefix="ckpt_",
            orbax_checkpointer=ocp.PyTreeCheckpointer(),
        )
        restored["step"] = jnp.asarray(int(restored["step"]), dtype=jnp.int32)
        training_state = training_state.replace(**restored)
        training_state = replicate_pytree_from_host(training_state, replicated)
        history = metadata["history"]
        train_loss = metadata["train_loss"]
        best_val_loss = metadata["best_val_loss"]
        best_epoch = metadata["best_epoch"]
        start_epoch = resume_epoch + 1
        print(
            f"auto-resume: restored from {latest_ckpt_dir} at epoch {resume_epoch}, "
            f"resuming at epoch {start_epoch}"
        )

    # Verify all GPU copies agree before training, including after checkpoint restore.
    # Checkpoints retain the full gradient-EMA and optimizer state.
    training_counter_values(
        training_state,
        context="training startup",
        announce=True,
    )
    assert_pytree_replicated(training_state, name="training startup state")

    def host_batches(
        indices: np.ndarray, rng: np.random.Generator | None
    ) -> Iterator[tuple[np.ndarray, ...]]:
        if args.balanced_pairs and rng is not None:
            indices = balanced_pair_indices(
                indices, dataset["depth"], family_ids, row_weights, args.batch_size, n_devices,
                cast(CraigSulemDNO, model).h_clip_max, rng,
            )
            rng = None
        for eta, xi, gxi, depth, rows in get_batches(
            dataset["eta"],
            dataset["xi"],
            dataset["gxi"],
            dataset["depth"],
            indices,
            args.batch_size,
            rng,
            device_count=n_devices,
        ):
            batch = (eta, xi, gxi, depth, family_ids[rows], row_weights[rows])
            clip = model.h_clip_max if isinstance(model, CraigSulemDNO) and model.mult_layers > 1 else None
            yield (*batch, pack_filter_rows(depth, n_devices, clip))

    seed_seq = np.random.SeedSequence(args.seed)
    epoch_seeds = seed_seq.spawn(args.epochs)
    # Hadamard folds this fixed key with the GPU index and restored optimizer step.
    train_rng = replicate_pytree_from_host(jax.random.PRNGKey(args.seed + 1), replicated)
    validation_rng = replicate_pytree_from_host(jax.random.PRNGKey(args.seed + 2), replicated)

    def evaluate_validation(current_params: FlatParams) -> dict[str, float]:
        # Full validation, fixed probes, and the same buffered metric reads as training.
        val_batch_losses: list[np.ndarray] = []
        val_batch_sizes: list[int] = []
        pending_val_losses: list[jax.Array] = []
        for batch_index, (eta_b, xi_b, gxi_b, depth_b, family_b, _, filter_rows) in enumerate(
            device_prefetch(host_batches(val_indices, None), sharding=data_sharding)
        ):
            val_batch_sizes.append(int(eta_b.shape[0]))
            compiled_eval_step = eval_steps[
                P("batch") if eta_b.shape[0] % n_devices == 0 else P(),
                args.hadamard_weight > 0.0 and batch_index % args.val_hadamard_interval == 0,
            ]
            batch_val_losses = compiled_eval_step(
                current_params, validation_rng, batch_index,
                eta_b, xi_b, gxi_b, depth_b, family_b, filter_rows,
            )
            pending_val_losses.append(batch_val_losses)
            if len(pending_val_losses) == args.metric_interval:
                val_batch_losses.extend(jax.device_get(pending_val_losses))
                pending_val_losses.clear()
        if pending_val_losses:
            val_batch_losses.extend(jax.device_get(pending_val_losses))

        losses = np.asarray(val_batch_losses, dtype=np.float64)
        means = np.average(losses[:, :4], axis=0, weights=val_batch_sizes)
        tangent_counts = losses[:, 4] * val_batch_sizes
        means[2] = np.dot(losses[:, 2], tangent_counts) / max(tangent_counts.sum(), 1.0)
        hadamard_selected = np.arange(len(losses)) % args.val_hadamard_interval == 0
        means[3] = np.average(losses[hadamard_selected, 3], weights=np.asarray(val_batch_sizes)[hadamard_selected])
        data, mode, tangent, hadamard = map(float, means)
        mechanism = float(np.average(losses[:, 6], weights=val_batch_sizes))
        score = data + args.mode_balanced_weight * mode + args.translation_tangent_weight * tangent + args.phase_mechanism_weight * mechanism
        if not np.isfinite(score):
            raise FloatingPointError("Non-finite validation selection score")
        metrics = {
            "val_loss": score,
            "val_l2_loss": float(np.average(losses[:, 5], weights=val_batch_sizes)),
            "val_data_loss": data,
            "val_mode_balanced_loss": mode,
            "val_translation_tangent_loss": tangent,
            "val_hadamard_loss": hadamard,
            "val_phase_mechanism_loss": mechanism,
        }
        family_totals = np.sum(losses[:, 7:] * np.asarray(val_batch_sizes)[:, None], axis=0).reshape(-1, 5)
        for family_id, (count, relative, residual, wins, data_sum) in zip(PhysicalFamilyId, family_totals):
            if count == 0:
                continue
            prefix = f"val_{family_id.name.lower()}"
            metrics[f"{prefix}_l2_loss"] = float(relative / count)
            metrics[f"{prefix}_baseline_ratio_floored"] = float(residual / count)
            metrics[f"{prefix}_baseline_win_fraction"] = float(wins / count)
            metrics[f"{prefix}_data_loss_share"] = float(data_sum / family_totals[:, 4].sum())
        return metrics

    # A raw-scored checkpoint must be re-scored before EMA-based early stopping.
    # Subsequent resumes retain their EMA score and patience history unchanged.
    if (history and args.weight_ema_decay > 0.0
            and int(training_state.step) > training_state.weight_ema_start_step
            and not history[-1].get("val_weight_ema", 0.0)):
        print(f"Revalidating epoch {start_epoch - 1} weight EMA before continuation", flush=True)
        history[-1].update(evaluate_validation(training_state.weight_ema_params))
        history[-1]["val_weight_ema"] = 1.0
        best_val_loss = history[-1]["val_loss"]
        best_epoch = start_epoch - 1
        # Only scores changed; do not overwrite the restored checkpoint payload.
        metadata_tmp = latest_ckpt_dir / "metadata.json.tmp"
        metadata_tmp.write_text(json.dumps({
            "epoch": start_epoch - 1, "train_loss": train_loss,
            "val_loss": best_val_loss, "history": history,
            "best_val_loss": best_val_loss, "best_epoch": best_epoch, "stats": stats,
        }, indent=2), encoding="utf-8")
        metadata_tmp.replace(metadata_path)
        print(f"EMA validation baseline: epoch {best_epoch}, loss {best_val_loss:.8g}", flush=True)

    # Retain the full training state and EMA shadow of the selected best epoch.
    if history and history[-1]["epoch"] == best_epoch and np.isfinite(best_val_loss):
        save_checkpoint(
            run_dir / "best_val_ckpt", state=training_state, history=history,
            best_val_loss=best_val_loss, best_epoch=best_epoch, stats=stats,
            async_manager=checkpoint_async_manager,
        )
    with open(run_dir / "train_log.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row) + "\n" for row in history)

    epoch_bar = tqdm(range(start_epoch, args.epochs + 1), desc="Epochs", leave=False)
    for epoch in epoch_bar:
        if args.stop_after_epoch and epoch > args.stop_after_epoch:
            break
        if 0 < args.early_stopping_patience <= epoch - 1 - best_epoch:
            print(f"Early stopping after epoch {epoch - 1}: no validation improvement for "
                  f"{args.early_stopping_patience} epochs; best epoch {best_epoch}, "
                  f"validation loss {best_val_loss:.8g}", flush=True)
            break
        epoch_start_step, epoch_start_optimizer_count = training_counter_values(
            training_state,
            context=f"epoch {epoch} start",
        )
        epoch_rng = np.random.default_rng(epoch_seeds[epoch - 1])
        batch_losses: list[float] = []
        train_batch_sizes: list[int] = []
        loss_sums: dict[str, float] = {}
        tangent_loss_sum = tangent_sample_count = 0.0
        hadamard_loss_sum = 0.0
        hadamard_batch_evaluation_count = 0.0
        pending_train_metrics: list[tuple[jax.Array, dict[str, jax.Array], int]] = []
        train_bar = tqdm(
            device_prefetch(host_batches(train_indices, epoch_rng), sharding=data_sharding),
            total=train_steps_per_epoch,
            desc=f"Train {epoch:03d}",
            leave=False,
        )
        for batch_index, (eta_b, xi_b, gxi_b, depth_b, family_b, weight_b, filter_rows) in enumerate(train_bar, 1):
            batch_size = int(eta_b.shape[0])
            step = epoch_start_step + batch_index - 1
            compiled_train_step = train_steps[
                P("batch") if batch_size % n_devices == 0 else P(),
                args.rollout_training_weight > 0.0
                and step >= (args.rollout_training_start_epoch - 1) * train_steps_per_epoch
                and step % args.rollout_training_interval == 0,
                args.hadamard_weight > 0.0 and step % args.hadamard_interval == 0,
            ]
            training_state, batch_loss, batch_metrics = compiled_train_step(
                training_state, train_rng, eta_b, xi_b, gxi_b, depth_b, family_b, weight_b, filter_rows,
            )
            pending_train_metrics.append((batch_loss, batch_metrics, batch_size))
            if len(pending_train_metrics) < args.metric_interval and batch_index < train_steps_per_epoch:
                continue
            first_buffered = batch_index - len(pending_train_metrics) + 1
            for offset, (batch_loss, batch_metrics, buffered_size) in enumerate(jax.device_get(pending_train_metrics)):
                batch_loss_value = float(batch_loss)
                if not np.isfinite(batch_loss_value):
                    bad = [name for name, value in batch_metrics.items() if not np.isfinite(value)]
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {first_buffered + offset}; "
                                             f"non-finite terms: {', '.join(bad) or 'none'}")
                batch_losses.append(batch_loss_value)
                train_batch_sizes.append(buffered_size)
                # Skipped Hadamard batches add zero loss and zero to the evaluation count.
                hadamard_loss_sum += float(batch_metrics.pop("hadamard_loss", 0.0))
                hadamard_batch_evaluation_count += float(batch_metrics.pop("hadamard_active", 0.0))
                # Translation loss is a mean over selected nonflat rows.
                selected_count = float(batch_metrics.pop("translation_tangent_fraction", 0.0)) * buffered_size
                tangent_sample_count += selected_count
                tangent_loss_sum += float(batch_metrics.pop("translation_tangent_loss", 0.0)) * selected_count
                # Other losses are batch means; convert them to sums over samples.
                for name, batch_mean in batch_metrics.items():
                    loss_sums[name] = loss_sums.get(name, 0.0) + float(batch_mean) * buffered_size
            pending_train_metrics.clear()
            train_bar.set_postfix(loss=batch_losses[-1], refresh=False)

        # Require one optimizer update per batch and matching counters across GPUs.
        epoch_end_step, epoch_end_optimizer_count = training_counter_values(
            training_state,
            context=f"epoch {epoch} end",
        )
        state_updates = epoch_end_step - epoch_start_step
        optimizer_updates = epoch_end_optimizer_count - epoch_start_optimizer_count
        expected_updates = len(batch_losses)
        if state_updates != expected_updates or optimizer_updates != expected_updates:
            raise RuntimeError(
                f"epoch {epoch}: expected {expected_updates} updates; "
                f"TrainState={state_updates}, optimizer={optimizer_updates}"
            )
        train_loss = float(np.average(batch_losses, weights=train_batch_sizes))

        ema_validation = args.weight_ema_decay > 0.0 and epoch_end_step > training_state.weight_ema_start_step
        validation = evaluate_validation(training_state.weight_ema_params if ema_validation else training_state.params)
        if ema_validation and history and not history[-1].get("val_weight_ema", 0.0):
            best_val_loss = float("inf")
        val_loss = validation["val_loss"]
        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            **validation,
            "val_weight_ema": float(ema_validation),
        }
        # Ordinary losses: total / samples. Hadamard: total / evaluated batches.
        samples_in_epoch = sum(train_batch_sizes)
        for name, total in loss_sums.items():
            epoch_record[name] = total / samples_in_epoch
        if loss_sums.get("rollout_active", 0.0) > 0:
            for name in ("rollout_data_loss", "rollout_mode_balanced_loss",
                         "rollout_translation_tangent_loss", "rollout_phase_mechanism_loss",
                         "rollout_valid_fraction", "rollout_weight"):
                epoch_record[name] = loss_sums[name] / loss_sums["rollout_active"]
        if args.translation_tangent_weight > 0.0:
            epoch_record["translation_tangent_loss"] = tangent_loss_sum / max(tangent_sample_count, 1.0)
        if hadamard_batch_evaluation_count:
            epoch_record["hadamard_loss"] = hadamard_loss_sum / hadamard_batch_evaluation_count
        history.append(epoch_record)
        epoch_bar.set_postfix(train_loss=train_loss, val_loss=val_loss)

        with open(run_dir / "train_log.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(history[-1]) + "\n")

        # Per-epoch checkpoint for preemption-safe resume. Overwrites prior latest_ckpt.
        save_checkpoint(
            run_dir / "latest_ckpt",
            state=training_state,
            history=history,
            best_val_loss=best_val_loss if val_loss >= best_val_loss else val_loss,
            best_epoch=best_epoch if val_loss >= best_val_loss else epoch,
            stats=stats,
            async_manager=checkpoint_async_manager,
        )
        if ema_validation:
            save_checkpoint(
                run_dir / "weight_ema_ckpt", state=training_state, history=history,
                best_val_loss=best_val_loss, best_epoch=best_epoch, stats=stats,
                async_manager=checkpoint_async_manager, weight_ema=True,
            )

        # Save a separate copy whenever validation improves.
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            save_checkpoint(
                run_dir / "best_val_ckpt",
                state=training_state,
                history=history,
                best_val_loss=best_val_loss,
                best_epoch=best_epoch,
                stats=stats,
                async_manager=checkpoint_async_manager,
            )

    summary_payload = {
        "dataset": args.dataset,
        "device": backend,
        "run_dir": str(run_dir),
        "hparams": config_payload,
        "train_loss": train_loss,
        "best_val_loss": best_val_loss,
        "best_epoch": best_epoch,
        "epochs_completed": history[-1]["epoch"],
        "runtime_seconds": perf_counter() - start_time,
    }
    with open(run_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    print(f"Saved results to {run_dir}")


if __name__ == "__main__":
    main()
