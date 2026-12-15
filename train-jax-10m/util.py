from __future__ import annotations

import json
import queue
import threading
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Sequence, cast

import jax
import jax.numpy as jnp
import numpy as np

from solver.gen_data.pipeline.types import DatasetSplit

FlatParams = dict[str, jax.Array]
StatsDict = dict[str, object]

_TRAINING_ARRAY_NAMES = ("eta", "xi", "gxi", "depth", "dataset_split", "x")


def replicate_pytree_from_host(tree: Any, sharding: jax.sharding.Sharding) -> Any:
    """Broadcast every array leaf through host memory before replication.

    Passing an already device-backed pytree directly to ``jax.device_put`` with
    replicated sharding can preserve only the primary device's local buffer and
    leave secondary replicas zero-filled.  A host round trip gives JAX a complete
    value to broadcast to every addressable device.
    """
    host_tree = jax.tree.map(
        lambda value: np.asarray(jax.device_get(value)),
        tree,
    )
    return jax.device_put(host_tree, sharding)


def assert_pytree_replicated(tree: Any, *, name: str) -> None:
    """Raise when any addressable replica differs from its primary copy."""
    path_leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    for path, leaf in path_leaves:
        if not isinstance(leaf, jax.Array) or len(leaf.addressable_shards) < 2:
            continue
        payloads = [np.asarray(shard.data) for shard in leaf.addressable_shards]
        reference = payloads[0]
        if not all(
            np.array_equal(payload, reference, equal_nan=True)
            for payload in payloads[1:]
        ):
            raise RuntimeError(f"{name} leaf {path} has divergent device replicas")


def load_dataset_arrays(dataset_path: Path) -> dict[str, np.ndarray]:
    """Memory-map the saved arrays without copying the dataset into RAM."""
    dataset = {
        name: np.load(dataset_path / f"{name}.npy", mmap_mode="r", allow_pickle=False)
        for name in _TRAINING_ARRAY_NAMES
    }
    eta = dataset["eta"]
    x = dataset["x"]
    if eta.ndim != 2 or x.shape != (eta.shape[1],):
        raise ValueError("Dataset eta and spatial grid have inconsistent shapes")
    if any(dataset[name].shape != eta.shape for name in ("xi", "gxi")):
        raise ValueError("Dataset fields have inconsistent shapes")
    if any(
        dataset[name].shape != (eta.shape[0],) for name in ("depth", "dataset_split")
    ):
        raise ValueError("Dataset row metadata has inconsistent shapes")
    if not np.isin(
        dataset["dataset_split"], tuple(split.value for split in DatasetSplit)
    ).all():
        raise ValueError("Dataset contains unknown splits")
    length = float((x[1] - x[0]) * x.size)
    if not np.isfinite(length) or length <= 0:
        raise ValueError("Dataset spatial grid has an invalid domain length")
    dataset["domain_length"] = np.asarray(length)
    return dataset


def _zero_mean_xi(xi: np.ndarray) -> np.ndarray:
    # G(eta) annihilates xi's constant mode. Center only gathered batches/chunks
    # so the read-only memory map stays unchanged and the full array is not copied.
    return xi - xi.mean(axis=1, keepdims=True)


def build_dataset_split_indices(
    dataset: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return all rows from the dataset's simulation-level splits."""
    dataset_split = np.asarray(dataset["dataset_split"])
    return (
        np.flatnonzero(dataset_split == DatasetSplit.TRAIN.value),
        np.flatnonzero(dataset_split == DatasetSplit.VALIDATION.value),
        np.flatnonzero(dataset_split == DatasetSplit.TEST.value),
    )


def _compute_selected_extrema(
    array: np.ndarray,
    indices: np.ndarray,
    *,
    chunk_size: int = 65_536,
    zero_mean: bool = False,
) -> tuple[float, float, float]:
    minimum = np.inf
    maximum = -np.inf
    for start in range(0, indices.size, chunk_size):
        selected = array[indices[start : start + chunk_size]]
        if zero_mean:
            selected = _zero_mean_xi(selected)
        minimum = min(minimum, float(np.min(selected)))
        maximum = max(maximum, float(np.max(selected)))
    return minimum, maximum, max(abs(minimum), abs(maximum))


def load_or_compute_stats(
    dataset_path: Path,
    dataset: dict[str, np.ndarray],
    *,
    indices: np.ndarray,
) -> StatsDict:
    """Cache normalization statistics for the supplied training rows."""
    stats_path = dataset_path / "stats.json"
    if stats_path.exists():
        cached = json.loads(stats_path.read_text(encoding="utf-8"))
        return cast(
            StatsDict,
            {
                name: cached[name]
                for name in (
                    "feature_min",
                    "feature_max",
                    "feature_absmax",
                    "target_min",
                    "target_max",
                    "target_absmax",
                )
            },
        )

    if indices.size == 0:
        raise ValueError(
            "Cannot compute normalization statistics from an empty selection"
        )

    eta_min, eta_max, eta_absmax = _compute_selected_extrema(dataset["eta"], indices)
    xi_min, xi_max, xi_absmax = _compute_selected_extrema(
        dataset["xi"], indices, zero_mean=True
    )
    target_min, target_max, target_absmax = _compute_selected_extrema(
        dataset["gxi"], indices
    )
    stats: StatsDict = {
        "feature_min": [eta_min, xi_min],
        "feature_max": [eta_max, xi_max],
        "feature_absmax": [eta_absmax, xi_absmax],
        "target_min": target_min,
        "target_max": target_max,
        "target_absmax": target_absmax,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


RawBatchTuple = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
InputNormalizer = Callable[[jax.Array, jax.Array], jax.Array]
ArrayNormalizer = Callable[[jax.Array], jax.Array]
NormalizerFunctions = tuple[InputNormalizer, ArrayNormalizer, ArrayNormalizer]


def make_normalizers(
    stats: StatsDict, mode: str = "minmax", *, dtype: np.dtype = np.dtype(np.float32),
) -> NormalizerFunctions:
    """Build input/target normalizers and the target inverse in the requested precision."""
    if mode == "scale":
        feature_absmax = np.asarray(
            cast(Sequence[float], stats["feature_absmax"]), dtype=dtype
        ).reshape((1, 1, 2))
        feat_scale = jnp.asarray(np.where(feature_absmax > 0, feature_absmax, 1.0))
        target_absmax = float(cast(float, stats["target_absmax"]))
        tgt_scale = jnp.asarray(target_absmax if target_absmax > 0 else 1.0, dtype=dtype)

        def norm_inputs(eta: jax.Array, xi: jax.Array) -> jax.Array:
            stacked = jnp.stack((eta, xi), axis=-1)
            return stacked / feat_scale

        def norm_targets(gxi: jax.Array) -> jax.Array:
            return (gxi[..., None]) / tgt_scale

        def denorm_targets(arr: jax.Array) -> jax.Array:
            return arr * tgt_scale

    else:
        feature_min, feature_max = (
            np.asarray(cast(Sequence[float], stats[name]), dtype=dtype).reshape(
                (1, 1, 2)
            )
            for name in ("feature_min", "feature_max")
        )
        feat_min = jnp.asarray(feature_min)
        feat_range = jnp.asarray(feature_max - feature_min + 1e-8)
        target_min = float(cast(float, stats["target_min"]))
        target_max = float(cast(float, stats["target_max"]))
        tgt_min = jnp.asarray(target_min, dtype=dtype)
        tgt_range = jnp.asarray(target_max - target_min + 1e-8, dtype=dtype)

        def norm_inputs(eta: jax.Array, xi: jax.Array) -> jax.Array:
            stacked = jnp.stack((eta, xi), axis=-1)
            return ((stacked - feat_min) / feat_range) * 2.0 - 1.0

        def norm_targets(gxi: jax.Array) -> jax.Array:
            return ((gxi[..., None] - tgt_min) / tgt_range) * 2.0 - 1.0

        def denorm_targets(arr: jax.Array) -> jax.Array:
            return ((arr + 1.0) * 0.5) * tgt_range + tgt_min

    return norm_inputs, norm_targets, denorm_targets


def balanced_pair_indices(
    indices: np.ndarray, depth: np.ndarray, family: np.ndarray, weight: np.ndarray,
    batch_size: int, device_count: int, clip: float, rng: np.random.Generator,
) -> np.ndarray:
    """Pair frames at equal depth and stratify each device's batch by family, weight and depth."""
    order = rng.permutation(indices)
    # Set aside a random tail before sorting. Only full device batches need pairing.
    full = order[:len(order) // batch_size * batch_size].reshape(-1, batch_size // device_count)
    n, width = full.shape
    if not n:
        return order

    rows = full.ravel()
    unclipped = depth[rows] < clip
    candidates = rows[unclipped]
    candidates = candidates[np.argsort(depth[candidates], kind="stable")]
    ends = np.flatnonzero(np.diff(depth[candidates], append=np.inf))
    paired = np.ones(len(candidates), dtype=bool)
    paired[ends[np.diff(ends, prepend=-1) % 2 == 1]] = False
    pairs = candidates[paired].reshape(-1, 2)
    # Clipped rows already share one filter. Leave them independent.
    singles = np.concatenate((candidates[~paired], rows[~unclipped]))

    # Both pools are already in clipped-depth order. Deal one member of each
    # consecutive stratum of n pairs or singles to every device batch.
    pairs = pairs[np.lexsort((weight[pairs[:, 0]], family[pairs[:, 0]]))]
    singles = singles[np.lexsort((weight[singles], family[singles]))]
    pair_columns, extra = divmod(len(pairs), n)
    for i in range(pair_columns):
        full[:, 2 * i:2 * i + 2] = rng.permutation(pairs[i * n:(i + 1) * n])
    single_columns = width - 2 * pair_columns - (2 if extra else 0)
    for i in range(single_columns):
        full[:, 2 * pair_columns + i] = rng.permutation(singles[i * n:(i + 1) * n])
    if extra:
        last = np.concatenate((pairs[-extra:], singles[single_columns * n:].reshape(-1, 2)))
        full[:, -2:] = rng.permutation(last)
    rng.permuted(full, axis=1, out=full)
    return order


def get_batches(
    eta: np.ndarray,
    xi: np.ndarray,
    gxi: np.ndarray,
    depth: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    rng: np.random.Generator | None,
    *,
    device_count: int = 1,
    rollout_rows: int = 0,
) -> Iterator[RawBatchTuple]:
    """Yield stored (eta, xi, gxi, depth, indices) without rounding or centering.
    An indivisible tail is split into a sharded
    prefix and fewer than device_count replicated rows."""
    ordered_indices = np.array(indices, copy=True)
    if rng is not None:
        rng.shuffle(ordered_indices)

    for start in range(0, ordered_indices.size, batch_size):
        end = min(start + batch_size, ordered_indices.size)
        divided_end = end - (end - start) % device_count
        for batch_indices in (
            ordered_indices[start:divided_end],
            ordered_indices[divided_end:end],
        ):
            if batch_indices.size:
                # Each shard rolls out its local prefix. Split the global prefix
                # and the remaining rows separately so the same examples roll out.
                if device_count > 1 and 0 < rollout_rows < batch_indices.size:
                    prefix = batch_indices[:rollout_rows].reshape(device_count, -1)
                    rest = batch_indices[rollout_rows:].reshape(device_count, -1)
                    batch_indices = np.concatenate((prefix, rest), axis=1).ravel()
                yield (
                    np.asarray(eta[batch_indices]),
                    np.asarray(xi[batch_indices]),
                    np.asarray(gxi[batch_indices]),
                    np.asarray(depth[batch_indices]).reshape(-1, 1),
                    batch_indices,
                )


def device_prefetch(
    iterator: Iterable[tuple[Any, ...]],
    *,
    sharding: jax.sharding.NamedSharding,
    depth: int = 2,
) -> Iterator[tuple[Any, ...]]:
    """Prefetch batches onto the GPU in a background thread.

    A tail indivisible by the device count is replicated, without dropping or
    padding rows. Producer runs ahead so copying overlaps with model compute.
    """
    q: queue.Queue = queue.Queue(maxsize=depth)
    sentinel: object = object()
    replicated = jax.sharding.NamedSharding(sharding.mesh, jax.sharding.PartitionSpec())

    def _producer() -> None:
        try:
            for item in iterator:
                destination = (
                    sharding
                    if item[0].shape[0] % sharding.mesh.size == 0
                    else replicated
                )
                q.put(tuple(jax.device_put(field, destination) for field in item))
        except BaseException as exc:  # surface in main thread
            q.put(exc)
        finally:
            q.put(sentinel)

    thread = threading.Thread(target=_producer, daemon=True)
    thread.start()
    while True:
        item = q.get()
        if item is sentinel:
            return
        if isinstance(item, BaseException):
            raise item
        yield item
