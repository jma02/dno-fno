"""Checkpoint loading and surrogate-driven rollout for JAX operator models."""

from __future__ import annotations

from functools import partial
import json
import sys
from pathlib import Path
from typing import Any, Callable, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import orbax.checkpoint as ocp
from flax.training import checkpoints

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
for _directory in (
    REPO_ROOT,
    REPO_ROOT / "models" / "fno-jax",
    REPO_ROOT / "models" / "dno-net",
):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from dno_net_v2 import CraigSulemDNO  # noqa: E402
from fno1d import FNO1d, MLP1d  # noqa: E402
from solver.solvers import time_integrator as ti  # noqa: E402
from solver.solvers.dno_series_jax import myfft, myifft  # noqa: E402


Predictor = Callable[[jnp.ndarray, jnp.ndarray], jnp.ndarray]
BatchedPredictor = Callable[[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]
StageRecords = tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]
GL2_ITERATIONS = 4


class LoadedRun(NamedTuple):
    model: Any
    params: dict[str, Any]
    config: dict[str, Any]
    stats: dict[str, Any]
    norm_mode: str
    epoch: int


def load_run(
    run_dir: str | Path,
    *,
    checkpoint: Literal[
        "best", "best_weight_ema", "latest", "final", "weight_ema"
    ] = "best",
    checkpoint_dir: str | Path | None = None,
    domain_length_override: float | None = None,
) -> LoadedRun:
    """Restore a JAX FNO, CS-DNO, or feed-forward correction checkpoint.

    ``best_weight_ema`` follows validation: raw weights until EMA starts, then
    the trained shadow. ``weight_ema`` reads an EMA-only inference export.
    """
    run_dir = Path(run_dir).resolve()
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if domain_length_override is not None:
        config["domain_length"] = float(domain_length_override)
    checkpoint_dir = (
        Path(checkpoint_dir).resolve() if checkpoint_dir is not None else run_dir
        / {
            "best": "best_val_ckpt",
            "best_weight_ema": "best_val_ckpt",
            "latest": "latest_ckpt",
            "final": "final_ckpt",
            "weight_ema": "weight_ema_ckpt",
        }[checkpoint]
    )
    metadata = json.loads(
        (checkpoint_dir / "metadata.json").read_text(encoding="utf-8")
    )
    epoch = int(metadata["epoch"])
    stats = metadata["stats"]
    norm_mode = str(config["norm"])

    model_name = str(config["model"])

    restored = checkpoints.restore_checkpoint(
        ckpt_dir=checkpoint_dir,
        target=None,
        step=epoch,
        prefix="ckpt_",
        orbax_checkpointer=ocp.PyTreeCheckpointer(),
    )
    use_shadow = False
    if metadata.get("params_kind") == "weight_ema":
        step = int(restored["step"])
        if step <= metadata["weight_ema_start_step"]:
            raise ValueError(
                f"{checkpoint_dir}: weight EMA has not started at step {step} and this export has no raw "
                f"parameters. Use the full-state checkpoint for epoch {epoch}."
            )
    elif checkpoint == "best_weight_ema":
        if "history" in metadata:
            use_shadow = bool(metadata["history"][-1]["val_weight_ema"])
        elif config["weight_ema_decay"] > 0.0:
            # score_epochs.sh copies only epoch and stats. Checkpoints are saved
            # after whole epochs with a fixed number of updates per epoch.
            step = int(restored["step"])
            schedule_steps = (step // epoch) * (config["schedule_epochs"] or config["epochs"])
            use_shadow = step > int(schedule_steps * config["weight_ema_start_fraction"])
    params = jax.tree_util.tree_map(
        lambda value: jnp.asarray(value, dtype=jnp.float32),
        restored["weight_ema_params" if use_shadow else "params"],
    )

    if model_name == "cs_dno":
        model = CraigSulemDNO(
            width=int(config["width"]),
            surface_feature_scales=tuple(map(float, config["cs_surface_feature_scales"])),
            n_blocks=int(config["n_blocks"]),
            latent=int(config["latent"]),
            nested_blocks=int(config["cs_nested_blocks"]),
            n_polys=int(config["cs_n_polys"]),
            surface_context_width=int(config["cs_surface_context_width"]),
            mult_hidden=int(config["cs_mult_hidden"]),
            mult_layers=int(config.get("cs_mult_layers", 1)),
            mult_residual=bool(config.get("cs_mult_residual", False)),
            mult_scaled_inputs=bool(config.get("cs_mult_scaled_inputs", False)),
            mult_depth_film=bool(config.get("cs_mult_depth_film", False)),
            context_hidden=int(config.get("cs_context_hidden", config["cs_surface_context_width"])),
            domain_length=float(config["domain_length"]),
            xi_scale=float(config["xi_scale"]),
            eta_scale=float(config["eta_scale"]),
            target_scale=float(config["target_scale"]),
        )
    elif model_name == "mlp":
        model = MLP1d(
            width=int(config["width"]), n_blocks=int(config["n_blocks"]),
            domain_length=float(config["domain_length"]),
            eta_scale=float(config["eta_scale"]), xi_scale=float(config["xi_scale"]),
            target_scale=float(config["target_scale"]),
        )
    elif model_name == "fno":
        model = FNO1d(
            modes=int(config["modes"]),
            width=int(config["width"]),
            n_blocks=int(config["n_blocks"]),
            domain_length=float(config["domain_length"]),
            xi_scale=float(config["xi_scale"]),
            target_scale=float(config["target_scale"]),
        )
    else:
        raise ValueError(f"unsupported checkpoint model: {model_name!r}")

    return LoadedRun(
        model=model,
        params=params,
        config=config,
        stats=stats,
        norm_mode=norm_mode,
        epoch=epoch,
    )


def build_predict_gxi_batched(
    loaded: LoadedRun, *, center_xi: bool = False,
) -> BatchedPredictor:
    """Build a JIT-compiled ``(eta, xi, log_depth) -> G(eta)xi`` predictor.

    ``eta`` and ``xi`` have shape ``(batch, nx)``. ``log_depth`` has shape
    ``(batch,)`` or ``(batch, 1)``. The returned field is mean-free per sample.
    With ``center_xi``, remove the physical potential's mean before conversion
    to float32, so a gauge offset cannot change the network's rounded inputs.
    CS-DNO evaluates G0 and G1 in float64 independently of the learned branch.
    """
    model_dtype = jnp.float32
    feature_min = target_min = 0.0
    if loaded.norm_mode == "scale":
        feature_scale = jnp.asarray(loaded.stats["feature_absmax"], dtype=model_dtype).reshape(1, 1, 2)
        feature_scale = jnp.where(feature_scale > 0, feature_scale, 1.0)
        target_scale = float(loaded.stats["target_absmax"]) or 1.0

    elif loaded.norm_mode == "minmax":
        feature_min = jnp.asarray(
            loaded.stats["feature_min"], dtype=model_dtype
        ).reshape(1, 1, 2)
        feature_max = jnp.asarray(
            loaded.stats["feature_max"], dtype=model_dtype
        ).reshape(1, 1, 2)
        feature_scale = feature_max - feature_min + 1e-8
        target_min = float(loaded.stats["target_min"])
        target_scale = float(loaded.stats["target_max"]) - target_min + 1e-8
    else:
        raise ValueError(f"unsupported normalization mode: {loaded.norm_mode!r}")

    @jax.jit
    def predict(
        eta: jnp.ndarray,
        xi: jnp.ndarray,
        log_depth: jnp.ndarray,
    ) -> jnp.ndarray:
        if center_xi:
            xi = xi - jnp.mean(xi, axis=-1, keepdims=True)
        features = jnp.stack((eta.astype(model_dtype), xi.astype(model_dtype)), axis=-1)
        if loaded.norm_mode == "scale":
            normalized = features / feature_scale
        else:
            normalized = ((features - feature_min) / feature_scale) * 2.0 - 1.0
        depth = jnp.asarray(log_depth, dtype=model_dtype).reshape(-1, 1)
        model = loaded.model
        if isinstance(model, CraigSulemDNO):
            # Differentiating the FP32 feature copy would amplify roundoff in xi.
            eta64 = eta.astype(jnp.float64) / model.eta_scale
            xi64 = xi.astype(jnp.float64) / model.xi_scale
            depth64 = log_depth.astype(jnp.float64).reshape(-1, 1)
            baseline = model._linear_baseline(xi64, depth64) + model._g1_baseline(eta64, xi64, depth64)
            correction = cast(jax.Array, model.apply({"params": loaded.params}, normalized, depth,
                                                     method=model.correction))
            scale = target_scale if loaded.norm_mode == "scale" else 0.5 * target_scale
            gxi = baseline * model.target_scale + correction[..., 0] * scale
            return (gxi - gxi.mean(axis=-1, keepdims=True)).astype(eta.dtype)
        output = model.apply({"params": loaded.params}, normalized, depth)
        if loaded.norm_mode == "scale":
            denormalized = output[..., 0] * target_scale
        else:
            denormalized = ((output[..., 0] + 1.0) * 0.5) * target_scale + target_min
        gxi = denormalized.astype(eta.dtype)
        return gxi - gxi.mean(axis=-1, keepdims=True)

    return predict


def _rhs_nonlinear_if_surrogate(
    state_hat: ti.SpectralState,
    time_value: float | jnp.ndarray,
    params: ti.SolverParams,
    predict_gxi: Predictor,
) -> ti.SpectralState:
    physical_hat = ti.apply_linear_flow_hat(state_hat, time_value, params)
    physical_state = ti.State(
        eta=myifft(physical_hat.eta_hat),
        xi=myifft(physical_hat.xi_hat),
    )
    eta_x = ti.spectral_dx(physical_state.eta, params.k)
    xi_x = ti.spectral_dx(physical_state.xi, params.k)
    gxi = predict_gxi(physical_state.eta, physical_state.xi)
    eta_t = gxi - ti.linear_dno_action(physical_state.xi, params.g0)
    xi_t = ti.dealiased_zakharov_xi_rhs(eta_x, xi_x, gxi)
    if params.filter_fraction < 1.0:
        eta_t = ti.apply_lowpass(eta_t, params.k, params.filter_fraction)
        xi_t = ti.apply_lowpass(xi_t, params.k, params.filter_fraction)
    nonlinear_hat = ti.SpectralState(
        eta_hat=myfft(eta_t, params.nx),
        xi_hat=myfft(xi_t, params.nx),
    )
    return ti.apply_linear_flow_hat(nonlinear_hat, -time_value, params)


def rollout_surrogate(
    initial: ti.State,
    times: jnp.ndarray,
    params: ti.SolverParams,
    predict_gxi: Predictor,
    *,
    substeps: int = 8,
    return_stages: bool = False,
) -> dict[str, jnp.ndarray]:
    """Integrate FP64 GL2; optional stage records retain unprojected physical states."""
    state = ti.State(
        eta=jnp.asarray(initial.eta, dtype=jnp.float64),
        xi=jnp.asarray(initial.xi, dtype=jnp.float64),
    )
    times = jnp.asarray(times, dtype=jnp.float64)
    state = ti.project_zero_mean_xi(state)

    def saved_dno(frame: ti.State) -> jnp.ndarray:
        # Match the reference diagnostics, not the full-band Gxi used by Bernoulli.
        return ti.apply_lowpass(predict_gxi(*frame), params.k, params.filter_fraction)

    initial_gxi = saved_dno(state)
    if times.shape[0] == 1:
        result = {
            "times": times,
            "eta": state.eta[None, :],
            "xi": state.xi[None, :],
            "gxi": initial_gxi[None, :],
        }
        if return_stages:
            result.update(
                stage_eta=jnp.empty((0, 2) + state.eta.shape, dtype=state.eta.dtype),
                stage_xi=jnp.empty((0, 2) + state.xi.shape, dtype=state.xi.dtype),
                stage_times=jnp.empty((0, 2), dtype=times.dtype),
                stage_weights=jnp.empty((0, 2), dtype=times.dtype),
            )
        return result

    rhs = partial(_rhs_nonlinear_if_surrogate, predict_gxi=predict_gxi)

    def step_fn(
        carry: ti.State,
        data: tuple[jnp.ndarray, jnp.ndarray],
    ) -> tuple[ti.State, tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, StageRecords | None]]:
        current_time, interval = data
        substep_dt = interval / substeps

        def body_fn(substep: int | jax.Array, substate: ti.State) -> tuple[ti.State, StageRecords | None]:
            stepped = ti.gauss_legendre_2_if_step(
                substate,
                current_time + substep_dt * substep,
                substep_dt,
                params,
                iterations=GL2_ITERATIONS,
                rhs=rhs,
                return_stages=return_stages,
            )
            if isinstance(stepped, ti.GL2StageResult):
                return ti.project_zero_mean_xi(stepped.state), (
                    stepped.stages.eta, stepped.stages.xi, stepped.times, stepped.weights,
                )
            return ti.project_zero_mean_xi(stepped), None

        stage_records = None
        if return_stages:
            next_state, stage_records = jax.lax.scan(
                lambda substate, substep: body_fn(substep, substate), carry, jnp.arange(substeps),
            )
        else:
            next_state = jax.lax.fori_loop(0, substeps, lambda index, value: body_fn(index, value)[0], carry)
        return next_state, (next_state.eta, next_state.xi, saved_dno(next_state), stage_records)

    intervals = times[1:] - times[:-1]
    _, (saved_eta, saved_xi, saved_gxi, stage_records) = jax.lax.scan(
        step_fn,
        state,
        (times[:-1], intervals),
    )
    result = {
        "times": times,
        "eta": jnp.concatenate((state.eta[None, :], saved_eta), axis=0),
        "xi": jnp.concatenate((state.xi[None, :], saved_xi), axis=0),
        "gxi": jnp.concatenate((initial_gxi[None, :], saved_gxi), axis=0),
    }
    if stage_records is not None:
        n_steps = (times.shape[0] - 1) * substeps
        result.update({
            key: values.reshape((n_steps,) + values.shape[2:])
            for key, values in zip(("stage_eta", "stage_xi", "stage_times", "stage_weights"), stage_records)
        })
    return result
