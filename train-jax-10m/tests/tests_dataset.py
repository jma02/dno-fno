"""CPU integration tests for saved dataset arrays."""

from __future__ import annotations

import ast
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from typing import Iterator

import jax
import jax.numpy as jnp
import numpy as np

from solver.gen_data.pipeline.batch_storage import save_completed_batch
from solver.gen_data.pipeline.types import (
    PhysicalFamilyId,
    SimulationRows,
)

TRAIN_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAIN_DIR))
sys.path.insert(0, str(TRAIN_DIR.parent))

from scripts.build_paper_dataset import build_dataset  # noqa: E402
from util import (  # noqa: E402
    balanced_pair_indices,
    build_dataset_split_indices,
    device_prefetch,
    get_batches,
    load_dataset_arrays,
    load_or_compute_stats,
    make_normalizers,
)


def _write_batch(
    root: Path,
    *,
    family_id: PhysicalFamilyId,
    simulation_count: int,
    accepted_local_indices: tuple[int, ...],
) -> Path:
    path = root / "batches" / family_id.name.lower() / "batch_000000.npz"
    frames_per_simulation = 2
    accepted = set(accepted_local_indices)
    save_completed_batch(
        path,
        tuple(f"group_{index}" for index in range(simulation_count)),
        tuple(
            SimulationRows(
                eta=np.full((frames_per_simulation, 4), local_index + 1.0),
                xi=np.full((frames_per_simulation, 4), local_index + 1.1)
                + np.linspace(-0.5, 0.5, 4),
                gxi=np.full((frames_per_simulation, 4), local_index + 0.9),
                depth=float(local_index + 1),
                time=np.arange(frames_per_simulation, dtype=np.float64),
            )
            if local_index in accepted
            else None
            for local_index in range(simulation_count)
        ),
        family_id=family_id,
        seed=42,
    )
    return path


def test_loads_readonly_arrays_and_keeps_simulation_splits() -> None:
    with tempfile.TemporaryDirectory() as raw_directory:
        root = Path(raw_directory)
        paths = tuple(
            _write_batch(
                root,
                family_id=family,
                simulation_count=6,
                accepted_local_indices=(0, 1, 2, 3, 4),
            )
            for family in PhysicalFamilyId
        )
        dataset_path = build_dataset(root / "dataset", paths)

        dataset = load_dataset_arrays(dataset_path)
        assert dataset["eta"].shape == (40, 4)
        assert all(
            isinstance(dataset[name], np.memmap) and not dataset[name].flags.writeable
            for name in ("eta", "xi", "gxi", "depth", "dataset_split", "x")
        )
        splits = build_dataset_split_indices(dataset)
        train_rows, validation_rows, test_rows = splits
        assert tuple(map(len, splits)) == (32, 4, 4)
        np.testing.assert_array_equal(np.sort(np.concatenate(splits)), np.arange(40))
        simulation_ids = np.load(dataset_path / "simulation_id.npy")
        np.testing.assert_array_equal(np.unique(simulation_ids), np.arange(20))
        for split_rows in splits:
            assert np.isin(simulation_ids, simulation_ids[split_rows]).sum() == len(
                split_rows
            )
        stored_xi = np.array(dataset["xi"])
        epoch_indices = []
        for seed in np.random.SeedSequence(17).spawn(2):
            batches = list(
                get_batches(
                    dataset["eta"],
                    dataset["xi"],
                    dataset["gxi"],
                    dataset["depth"],
                    train_rows,
                    batch_size=7,
                    rng=np.random.default_rng(seed),
                )
            )
            batch_indices = np.concatenate([batch[-1] for batch in batches])
            np.testing.assert_array_equal(np.sort(batch_indices), train_rows)
            assert len(batches[-1][-1]) == 4
            np.testing.assert_array_equal(
                np.concatenate([batch[1] for batch in batches]),
                (stored_xi - stored_xi.mean(axis=1, keepdims=True))[batch_indices],
            )
            epoch_indices.append(batch_indices)
        assert not np.array_equal(*epoch_indices)
        for name in ("eta", "gxi"):
            array = np.load(dataset_path / f"{name}.npy", mmap_mode="r+")
            array[np.concatenate((validation_rows, test_rows))] = 999.0
            array.flush()
        stats = load_or_compute_stats(dataset_path, dataset, indices=train_rows)
        centered_xi = stored_xi[train_rows] - stored_xi[train_rows].mean(
            axis=1, keepdims=True
        )
        assert np.asarray(stats["feature_absmax"])[1] == np.abs(centered_xi).max()
        assert (
            np.asarray(stats["feature_absmax"])[0]
            == np.abs(dataset["eta"][train_rows]).max()
            < 999
        )
        assert stats["target_absmax"] == np.abs(dataset["gxi"][train_rows]).max() < 999
        np.testing.assert_array_equal(dataset["xi"], stored_xi)


def test_normalizers_preserve_both_modes_and_constant_fields() -> None:
    for values in (
        np.arange(12).reshape(2, 6) - 3,
        np.zeros((2, 6)),
        np.full((2, 6), 2),
    ):
        eta, xi, gxi = (
            jnp.asarray(values * factor, dtype=jnp.float32) for factor in (1, -2, 3)
        )
        features = np.stack((eta, xi), axis=-1)
        minimum, maximum = features.min(axis=(0, 1)), features.max(axis=(0, 1))
        scales = np.abs(features).max(axis=(0, 1))
        target_min, target_max, target_scale = map(
            float, (gxi.min(), gxi.max(), jnp.abs(gxi).max())
        )
        stats = {
            "feature_min": minimum.tolist(),
            "feature_max": maximum.tolist(),
            "feature_absmax": scales.tolist(),
            "target_min": target_min,
            "target_max": target_max,
            "target_absmax": target_scale,
        }
        for mode in ("scale", "minmax"):
            norm_inputs, norm_targets, denorm_targets = make_normalizers(stats, mode)
            inputs = jax.jit(norm_inputs)(eta, xi)
            targets = jax.jit(norm_targets)(gxi)
            expected_inputs = (
                features / np.where(scales > 0, scales, 1)
                if mode == "scale"
                else (features - minimum) / (maximum - minimum + 1e-8) * 2 - 1
            )
            expected_targets = (
                np.asarray(gxi) / (target_scale or 1)
                if mode == "scale"
                else (np.asarray(gxi) - np.float32(target_min))
                / np.float32(target_max - target_min + 1e-8)
                * 2
                - 1
            )
            assert inputs.dtype == targets.dtype == jnp.float32
            np.testing.assert_allclose(inputs, expected_inputs, rtol=1e-6, atol=1e-6)
            np.testing.assert_allclose(
                targets[..., 0], expected_targets, rtol=1e-6, atol=1e-6
            )
            np.testing.assert_allclose(
                jax.jit(denorm_targets)(targets)[..., 0], gxi, rtol=1e-6, atol=1e-6
            )


def test_batches_and_normalizers_keep_arithmetic() -> None:
    eta = np.asarray([[0.031, -0.019, 0.047], [0.008, -0.013, 0.023]], dtype=np.float32)
    xi = np.asarray([[1.0, 1.00000012, 0.99999976], [0.31, -0.17, 0.11]], dtype=np.float32)
    target = eta * np.float32(0.37)
    depth = np.asarray([0.1234567890123, 7.1234567890123], dtype=np.float64)
    rows = np.arange(2)
    original = tuple(array.copy() for array in (eta, xi, target, depth))
    batch = next(get_batches(eta, xi, target, depth, rows, 2, None))
    expected_xi = xi - xi.mean(axis=1, keepdims=True)
    expected_depth = np.log(np.clip(depth.astype(np.float32), 1e-12, None))[:, None]
    np.testing.assert_array_equal(batch[0], eta)
    np.testing.assert_array_equal(batch[1], expected_xi)
    np.testing.assert_array_equal(batch[2], target)
    np.testing.assert_array_equal(batch[3], expected_depth)
    assert all(field.dtype == np.float32 for field in batch[:4])
    for actual, expected in zip((eta, xi, target, depth), original, strict=True):
        np.testing.assert_array_equal(actual, expected)
    feature_scales, target_scale = np.asarray([0.134123456789, 0.317123456789]), 0.797123456789
    stats = {"feature_absmax": feature_scales.tolist(), "target_absmax": target_scale}
    normalize32, normalize_target32, denormalize32 = make_normalizers(stats, "scale")
    scales32 = jnp.asarray(feature_scales, dtype=jnp.float32).reshape(1, 1, 2)
    target_scale32 = jnp.float32(target_scale)
    expected32 = jax.jit(lambda e, z: jnp.stack((e, z), axis=-1) / scales32)(eta, xi)
    np.testing.assert_array_equal(jax.jit(normalize32)(eta, xi), expected32)
    expected_target32 = jax.jit(lambda q: q[..., None] / target_scale32)(target)
    np.testing.assert_array_equal(jax.jit(normalize_target32)(target), expected_target32)
    np.testing.assert_array_equal(jax.jit(denormalize32)(expected_target32), expected_target32 * target_scale32)
    with jax.enable_x64(True):
        normalize, normalize_target, denormalize = make_normalizers(stats, "scale", dtype=np.dtype(np.float64))
        batch = tuple(field.astype(np.float64) for field in batch[:3])
        features = jax.jit(normalize)(jnp.asarray(batch[0]), jnp.asarray(batch[1]))
        targets = jax.jit(normalize_target)(jnp.asarray(batch[2]))
        expected_features = np.stack(batch[:2], axis=-1) / feature_scales
        expected_targets = batch[2][..., None] / target_scale
        assert features.dtype == targets.dtype == jnp.float64
        np.testing.assert_allclose(features, expected_features, rtol=2e-16, atol=1e-17)
        np.testing.assert_allclose(targets, expected_targets, rtol=2e-16, atol=1e-17)
        np.testing.assert_allclose(jax.jit(denormalize)(targets)[..., 0], batch[2], rtol=3e-16)


def test_balanced_pairs_stay_on_one_device_and_preserve_the_tail() -> None:
    depth = np.repeat([0.1, 0.2, 0.3, 0.4, 6.0], [3, 4, 2, 3, 7])
    indices = np.arange(depth.size)
    family = np.where(depth < 5, 2, 4)
    for seed in range(12):
        order = balanced_pair_indices(
            indices, depth, family, np.ones_like(depth), 8, 2, 5.0, np.random.default_rng(seed)
        )
        np.testing.assert_array_equal(np.sort(order), indices)
        np.testing.assert_array_equal(order[-3:], np.random.default_rng(seed).permutation(indices)[-3:])
        batches = depth[order[:-3]].reshape(-1, 4)
        pairs_per_device = np.zeros(len(batches), dtype=int)
        for h in np.unique(depth[depth < 5]):
            counts = np.count_nonzero(batches == h, axis=1)
            assert (counts // 2).sum() == counts.sum() // 2
            pairs_per_device += counts // 2
        assert np.ptp(pairs_per_device) <= 1


def test_prefetch_preserves_batches_and_producer_exceptions() -> None:
    mesh = jax.sharding.Mesh(np.asarray(jax.local_devices()), axis_names=("batch",))
    sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))
    batch = (np.arange(mesh.size * 4).reshape(mesh.size, 4), np.ones((mesh.size, 1)))
    assert list(device_prefetch((), sharding=sharding, depth=1)) == []
    prefetched = list(device_prefetch((batch, batch), sharding=sharding, depth=1))
    assert len(prefetched) == 2
    for result in prefetched:
        for actual, expected in zip(result, batch, strict=True):
            np.testing.assert_array_equal(actual, expected)

    for expected_error in (RuntimeError("producer failure"), KeyboardInterrupt()):

        def failing_batches() -> Iterator[tuple[np.ndarray, ...]]:
            yield batch
            raise expected_error

        stream = device_prefetch(failing_batches(), sharding=sharding, depth=1)
        for actual, expected in zip(next(stream), batch, strict=True):
            np.testing.assert_array_equal(actual, expected)
        try:
            next(stream)
        except BaseException as error:
            assert error is expected_error
        else:
            raise AssertionError("Producer failure did not reach the consumer")



def test_surface_feature_rms_uses_normalized_training_rows() -> None:
    path = TRAIN_DIR / "1d_dno_fno_jax_ema_grad.py"
    branch = next(
        node for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
        and isinstance(node.test.comparators[0], ast.Constant) and node.test.comparators[0].value == "cs_dno"
    )
    # Run the fitting statements, which end before the model is constructed.
    end = next(index for index, node in enumerate(branch.body) if isinstance(node, ast.Assign)
               and isinstance(node.targets[0], ast.Name) and node.targets[0].id == "model")
    code = compile(ast.Module(body=branch.body[:end], type_ignores=[]), str(path), "exec")
    nx, eta_scale = 64, 2.0
    train_indices = np.arange(0, 1200, 2)
    x = np.arange(nx) * (2 * np.pi / nx)
    for amplitude, length in ((0.0, 2 * np.pi), (0.25, 2 * np.pi), (0.25, 4 * np.pi)):
        args = SimpleNamespace(cs_n_polys=3)
        modes = np.asarray([3, 11])
        amplitudes = amplitude * np.asarray([1.0, 0.4])
        wave_numbers = (2 * np.pi / length) * modes
        cosine = amplitudes[:, None] * np.cos(modes[:, None] * x)
        sine = amplitudes[:, None] * np.sin(modes[:, None] * x)
        field = cosine.sum(axis=0)
        features = np.stack((
            field, field**2, field**3, -(wave_numbers[:, None] * sine).sum(axis=0),
            (-wave_numbers[:, None]**2 * cosine).sum(axis=0),
            (np.sqrt(wave_numbers)[:, None] * cosine).sum(axis=0), sine.sum(axis=0),
        ), axis=-1)
        # Interleaved held-out rows must not affect fitting, including the zero floor.
        eta = np.full((1200, nx), 1e9, dtype=np.float32)
        eta[train_indices] = eta_scale * field
        namespace = {
            "np": np, "args": args, "dataset": {"eta": eta}, "train_indices": train_indices,
            "eta_scale": eta_scale, "domain_length": length, "nx": nx,
        }
        exec(code, namespace)
        expected = np.maximum(np.sqrt(np.mean(features**2, axis=0)), 1e-12)
        np.testing.assert_allclose(args.cs_surface_feature_scales, expected, rtol=1e-6)
        np.testing.assert_array_equal(np.sort(namespace["feature_rows"]), train_indices)

def main() -> int:
    test_loads_readonly_arrays_and_keeps_simulation_splits()
    test_normalizers_preserve_both_modes_and_constant_fields()
    test_batches_and_normalizers_keep_arithmetic()
    test_prefetch_preserves_batches_and_producer_exceptions()
    test_surface_feature_rms_uses_normalized_training_rows()
    print(
        "[PASS] dataset splits, epoch shuffles, train-only/cache stats, both normalizers, prefetch"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
