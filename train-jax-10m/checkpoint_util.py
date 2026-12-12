from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, TypedDict, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import struct
from flax.training import checkpoints
from flax.training import train_state
import orbax.checkpoint as ocp


def batched_muon() -> optax.GradientTransformation:
    """Apply Optax Muon to equally shaped matrices together, with one norm per matrix."""
    muon = optax.contrib.scale_by_muon()
    matrix_update = cast(Callable[[jax.Array, Any], tuple[jax.Array, Any]], muon.update)

    def update(updates: optax.Updates, state: Any, params: optax.Params | None = None) -> tuple[optax.Updates, Any]:
        gradients, tree = jax.tree.flatten(updates)
        if not gradients:
            return muon.update(updates, state, params)
        momenta = jax.tree.leaves(state.mu)
        groups = defaultdict(list)
        for i, grad in enumerate(gradients):
            groups[grad.shape, grad.dtype].append(i)
        axes = state._replace(count=None, mu=0, ns_coeffs=None)
        grouped_update = jax.vmap(matrix_update, in_axes=(0, axes), out_axes=(0, axes))
        next_state = state
        for indices in groups.values():
            if len(indices) == 1:
                i = indices[0]
                gradients[i], next_state = matrix_update(gradients[i], state._replace(mu=momenta[i]))
                momenta[i] = next_state.mu
            else:
                group_grads = jnp.stack([gradients[i] for i in indices])
                group_state = state._replace(mu=jnp.stack([momenta[i] for i in indices]))
                group_updates, next_state = grouped_update(group_grads, group_state)
                for i, delta, mu in zip(indices, group_updates, next_state.mu):
                    gradients[i], momenta[i] = delta, mu
        return tree.unflatten(gradients), next_state._replace(mu=tree.unflatten(momenta))

    return optax.GradientTransformation(muon.init, update)


def scale_by_neuron_norm(beta: float = 0.95, eps: float = 1e-8) -> optax.GradientTransformation:
    """NorMuon's neuron-wise step (Li et al. 2025) after Muon: divide each output column of an (in, out) update by the
    root of its running mean square over inputs, then restore the update's Frobenius norm so the Muon learning rate
    keeps its meaning (a uniform start-up bias in the running mean cancels in that rescale)."""

    def init(params: optax.Params) -> Any:
        return jax.tree.map(lambda p: jnp.zeros(p.shape[-1], p.dtype), params)

    def update(updates: optax.Updates, state: Any, params: optax.Params | None = None) -> tuple[optax.Updates, Any]:
        del params
        second = jax.tree.map(lambda u, v: beta * v + (1 - beta) * jnp.mean(u * u, axis=-2), updates, state)
        scaled = jax.tree.map(lambda u, v: u / (jnp.sqrt(v) + eps), updates, second)
        return jax.tree.map(lambda n, u: n * (jnp.linalg.norm(u) / (jnp.linalg.norm(n) + eps)), scaled, updates), second

    return optax.GradientTransformation(init, update)


class SoapState(NamedTuple):
    step: jax.Array
    groups: tuple[dict[str, jax.Array], ...]  # per same-shape group: stacked moments, Shampoo factors, eigenbases


def batched_soap(b1: float = 0.95, b2: float = 0.95, eps: float = 1e-8, refresh: int = 10) -> optax.GradientTransformation:
    """SOAP (Vyas et al. 2024, arXiv:2409.11321) on 2-D kernels, equally shaped matrices batched together: Adam in the
    eigenbasis of the Shampoo factors E[G G^T] and E[G^T G] (decay b2). The first update only eigendecomposes them and
    returns zero; every `refresh` updates after it the bases are recomputed. Follows the reference implementation
    (github.com/nikhilvyas/SOAP, JAX port haydn-jones/SOAP_JAX) with two changes: the refresh is an exact batched
    eigendecomposition in place of one QR power step (batched QR is ~5x slower on our GPUs), and each update is rescaled
    to an orthogonalized Muon update's Frobenius norm, sqrt(min(m, n)) * sqrt(max(1, n / m)), so --muon_lr keeps its
    meaning; Adam's bias correction cancels in that rescale."""

    def grouped(leaves: list[jax.Array]) -> list[list[int]]:
        groups = defaultdict(list)
        for i, leaf in enumerate(leaves):
            groups[leaf.shape, leaf.dtype].append(i)
        return list(groups.values())

    def init(params: optax.Params) -> SoapState:
        leaves = jax.tree.leaves(params)
        groups = []
        for indices in grouped(leaves):
            (m, n), dtype, g = leaves[indices[0]].shape, leaves[indices[0]].dtype, len(indices)
            shapes = {"mu": (m, n), "nu": (m, n), "left": (m, m), "right": (n, n), "q_left": (m, m), "q_right": (n, n)}
            groups.append({name: jnp.zeros((g, *shape), dtype) for name, shape in shapes.items()})
        return SoapState(jnp.zeros([], jnp.int32), tuple(groups))

    def update(updates: optax.Updates, state: Any, params: optax.Params | None = None) -> tuple[optax.Updates, Any]:
        del params
        gradients, tree = jax.tree.flatten(updates)
        count = cast(jax.Array, optax.safe_int32_increment(state.step))
        next_groups = []
        for indices, s in zip(grouped(gradients), state.groups):
            g = jnp.stack([gradients[i] for i in indices])
            left = b2 * s["left"] + (1 - b2) * g @ g.mT
            right = b2 * s["right"] + (1 - b2) * g.mT @ g

            def first() -> tuple[jax.Array, ...]:
                bases = [jnp.flip(jnp.linalg.eigh(factor)[1], -1) for factor in (left, right)]
                return jnp.zeros_like(g), s["mu"], s["nu"], *bases

            def later() -> tuple[jax.Array, ...]:
                rotated = s["q_left"].mT @ g @ s["q_right"]
                mu = b1 * s["mu"] + (1 - b1) * rotated
                nu = b2 * s["nu"] + (1 - b2) * rotated * rotated
                step = s["q_left"] @ (mu / (jnp.sqrt(nu) + eps)) @ s["q_right"].mT

                def refreshed() -> tuple[jax.Array, ...]:
                    # nu's rows / columns follow the old basis vectors in falling order of estimated eigenvalue, which
                    # the new bases (descending) inherit.
                    order = jnp.argsort(-jnp.einsum("gij,gik,gkj->gj", s["q_left"], left, s["q_left"]), axis=-1)
                    nu_sorted = jnp.take_along_axis(nu, order[:, :, None], axis=1)
                    order = jnp.argsort(-jnp.einsum("gij,gik,gkj->gj", s["q_right"], right, s["q_right"]), axis=-1)
                    nu_sorted = jnp.take_along_axis(nu_sorted, order[:, None, :], axis=2)
                    q_left, q_right = (jnp.flip(jnp.linalg.eigh(factor)[1], -1) for factor in (left, right))
                    mu_new = q_left.mT @ (s["q_left"] @ mu @ s["q_right"].mT) @ q_right
                    # float32 eigh now and then returns NaN eigenvectors for finite factors (seen on the 4x320 kernels
                    # at ~5000 updates; the reference retries in float64); such a matrix keeps its previous bases and
                    # moments until the next refresh.
                    left_ok, right_ok = (jnp.isfinite(q).all((1, 2)) for q in (q_left, q_right))
                    jax.lax.cond((left_ok & right_ok).all(), lambda: None, lambda: jax.debug.print(
                        f"SOAP: float32 eigh returned NaN at update {{c}} for {g.shape[0]} x {g.shape[1:]} kernels "
                        "(left factor failed in {l}, right in {r}); those keep their previous bases",
                        c=count, l=(~left_ok).sum(), r=(~right_ok).sum()))
                    ok = (left_ok & right_ok)[:, None, None]
                    pairs = ((mu_new, mu), (nu_sorted, nu), (q_left, s["q_left"]), (q_right, s["q_right"]))
                    return tuple(cast(jax.Array, jnp.where(ok, new, old)) for new, old in pairs)

                return step, *jax.lax.cond((count - 1) % refresh == 0, refreshed,
                                           lambda: (mu, nu, s["q_left"], s["q_right"]))

            step, mu, nu, q_left, q_right = jax.lax.cond(count == 1, first, later)
            m, n = g.shape[1:]
            target = np.sqrt(min(m, n)) * np.sqrt(max(1.0, n / m))
            step = step * (target / (jnp.linalg.norm(step, axis=(1, 2), keepdims=True) + 1e-30))
            for i, delta in zip(indices, step):
                gradients[i] = delta
            next_groups.append({"mu": mu, "nu": nu, "left": left, "right": right, "q_left": q_left, "q_right": q_right})
        return tree.unflatten(gradients), SoapState(count, tuple(next_groups))

    return optax.GradientTransformation(init, update)


class CheckpointMetadata(TypedDict):
    epoch: int
    train_loss: float
    val_loss: float
    history: list[dict[str, float]]
    best_val_loss: float
    best_epoch: int
    stats: dict[str, object]


class WeightEMATrainState(train_state.TrainState):
    weight_ema_params: Any = None
    weight_ema_decay: float = struct.field(pytree_node=False, default=0.0)
    weight_ema_start_step: int = struct.field(pytree_node=False, default=0)

    def apply_gradients(self, *, grads: Any, **kwargs: Any) -> WeightEMATrainState:
        state = cast(WeightEMATrainState, super().apply_gradients(grads=grads, **kwargs))
        if self.weight_ema_decay > 0.0:
            # Select on device. Branching on the full tree synchronizes the host every update.
            smoothed = optax.incremental_update(state.params, self.weight_ema_params, 1.0 - self.weight_ema_decay)
            active = state.step > self.weight_ema_start_step
            first = self.step == self.weight_ema_start_step
            shadow = jax.tree.map(
                lambda raw, avg, old: jnp.where(active, jnp.where(first, raw, avg), old),
                state.params, smoothed, self.weight_ema_params,
            )
            state = state.replace(weight_ema_params=shadow)
        return state


def save_checkpoint(
    output_dir: Path,
    state: WeightEMATrainState,
    history: list[dict[str, float]],
    best_val_loss: float,
    best_epoch: int,
    stats: dict[str, object],
    async_manager: checkpoints.AsyncManager,
    *,
    weight_ema: bool = False,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    if weight_ema:
        payload = {"params": jax.device_get(state.weight_ema_params), "step": int(state.step)}
        metadata = {
            "epoch": int(history[-1]["epoch"]), "stats": stats,
            "params_kind": "weight_ema", "weight_ema_decay": state.weight_ema_decay,
            "weight_ema_start_step": state.weight_ema_start_step,
        }
    else:
        host_state = jax.device_get(state)
        payload = {
            "params": host_state.params, "opt_state": host_state.opt_state,
            "step": int(host_state.step),
        }
        if host_state.weight_ema_params is not None:
            payload["weight_ema_params"] = host_state.weight_ema_params
        metadata = {
            "epoch": int(history[-1]["epoch"]),
            "train_loss": history[-1]["train_loss"], "val_loss": history[-1]["val_loss"],
            "history": history, "best_val_loss": best_val_loss,
            "best_epoch": best_epoch, "stats": stats,
        }
    payload = {
        name: value if name == "step" else jax.tree_util.tree_map(np.asarray, value)
        for name, value in payload.items()
    }
    checkpoints.save_checkpoint(
        ckpt_dir=output_dir,
        target=payload,
        step=metadata["epoch"],
        prefix="ckpt_",
        keep=2,
        overwrite=True,
        async_manager=async_manager,
        orbax_checkpointer=ocp.PyTreeCheckpointer(),
    )
    # Publish metadata only after its checkpoint is complete.
    async_manager.wait_previous_save()
    metadata_path = output_dir / "metadata.json"
    metadata_tmp = output_dir / "metadata.json.tmp"
    metadata_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    metadata_tmp.replace(metadata_path)


def read_parameter_update_count(update_counter: jax.Array, *, counter_name: str) -> int:
    """Read an update count, requiring agreement across local devices."""
    update_counts_per_device = [
        int(np.asarray(device_copy.data))
        for device_copy in update_counter.addressable_shards
    ]
    if len(set(update_counts_per_device)) != 1:
        raise RuntimeError(
            f"{counter_name} differs across devices: {update_counts_per_device}"
        )
    return update_counts_per_device[0]


def training_counter_values(
    state: WeightEMATrainState,
    *,
    context: str,
    announce: bool = False,
) -> tuple[int, int]:
    """Validate replicated TrainState/Adam/schedule counters."""
    state_step = read_parameter_update_count(
        cast(jax.Array, state.step),
        counter_name=f"{context} TrainState.step",
    )
    optimizer_state = cast(tuple[Any, ...], state.opt_state)[1]
    if isinstance(optimizer_state, optax.PartitionState):  # --muon_lr: count the AdamW part
        optimizer_state = optimizer_state.inner_states["adamw"].inner_state
    optimizer_state = cast(tuple[optax.ScaleByAdamState, object, optax.ScaleByScheduleState], optimizer_state)
    adam_step = read_parameter_update_count(
        cast(jax.Array, optimizer_state[0].count),
        counter_name=f"{context} Adam count",
    )
    schedule_step = read_parameter_update_count(
        cast(jax.Array, optimizer_state[-1].count),
        counter_name=f"{context} LR schedule count",
    )
    if adam_step != schedule_step:
        raise RuntimeError(
            f"{context} optimizer counters disagree: Adam={adam_step}, "
            f"schedule={schedule_step}"
        )
    if announce:
        print(
            f"{context}: replicated counters verified "
            f"(state.step={state_step}, optimizer_count={schedule_step})"
        )
    return state_step, schedule_step
