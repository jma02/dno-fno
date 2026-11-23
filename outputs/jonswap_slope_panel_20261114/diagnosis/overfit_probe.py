"""Architecture floor probe: train fresh CS-DNO variants on a fixed set of training states and measure how far below
M3 each can fit them. Not a training experiment: a diagnostic of what the architecture can represent.

States: N random train-split rows of one regime of the old dataset (outputs/paper_dataset_jonswap_slope_20261114), plus
held-out test-split rows of the same regime. Loss: the production data loss (per-row relative error on |k| <= 128,
float32). Reported: one-step error / |G - G0 - G1| (geomean) on the fitted and held-out rows, and M3's on the same rows.

Variants: base (the paper config), depthfeat (+ surface feature tanh(h|D|) H eta), nested2 (2 of the 8 blocks nested),
latent8 (8 branches per block), init60 (the paper config started from the epoch-60 retrain: can the deployed
representation itself go below M3 on these states?).

    uv run --no-sync outputs/jonswap_slope_panel_20261114/diagnosis/overfit_probe.py FAMILY REGIME VARIANT STEPS BATCH LR
"""
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path("/home/johnma/dno-fno")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "models/dno-net"))
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from flax import linen as nn  # noqa: E402

from dno_net_v2 import CraigSulemBlock, CraigSulemDNO  # noqa: E402
from solver.gen_data.pipeline.types import PhysicalFamilyId  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

jax.config.update("jax_enable_x64", True)
family, regime_name, variant = sys.argv[1:4]
steps, batch_size, peak_lr = int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
A = ROOT / "outputs/paper_dataset_jonswap_slope_20261114/arrays"
config = json.loads((ROOT / "outputs/c27_nested_b16_jonswap_slope_20261114/config.json").read_text())
stats = json.loads((ROOT / "outputs/jonswap_slope_panel_20261114/retrain_ckpts/epoch60/metadata.json").read_text())["stats"]

family_ids = np.load(A / "family_id.npy", mmap_mode="r")
block = np.flatnonzero(family_ids == int(PhysicalFamilyId[family.upper()]))
rows = np.arange(block[0], block[-1] + 1)
groups = np.load(A / "parameter_group_id.npy", mmap_mode="r")[rows].astype(str)
split = np.load(A / "dataset_split.npy", mmap_mode="r")[rows]
if family == "jonswap_tma":
    regime = np.array([("two" if "right_0p5" in g else "one") + "-way-" + g.split("__")[0] for g in groups])
else:
    regime = np.array([("two" if 0 < int(m[3]) < int(m[2]) else "one") + f"-way-{m[1]}"
                       for m in (re.fullmatch(r"(main|steep)_m(\d)_q(\d)", g) for g in groups)])
rng = np.random.default_rng(0)
fit_rows = rows[np.sort(rng.choice(np.flatnonzero((split == "train") & (regime == regime_name)), 4096, replace=False))]
held_rows = rows[np.sort(rng.choice(np.flatnonzero((split == "test") & (regime == regime_name)), 512, replace=False))]


def load(selection: np.ndarray) -> dict[str, np.ndarray]:
    return {name: np.asarray(np.load(A / f"{name}.npy", mmap_mode="r")[selection], dtype=np.float64)
            for name in ("eta", "xi", "gxi", "depth")}


fit, held = load(fit_rows), load(held_rows)
nx = fit["eta"].shape[-1]
k = np.arange(nx // 2 + 1, dtype=float)


def reference(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """|G - G0 - G1| and M3's error per row, on |k| <= 128."""
    keep = k <= 128
    norms, m3 = [], []
    for s in np.array_split(np.arange(data["eta"].shape[0]), 16):
        terms = np.asarray(dno_series_eval(data["eta"][s], data["xi"][s], k, data["depth"][s, None], order=6,
                                           pad_factor=8, return_terms=True))
        spec = lambda field: np.fft.rfft(field, axis=-1)[..., keep]  # noqa: E731
        norms.append(np.linalg.norm(spec(terms[:, 2:].sum(1)), axis=-1))
        m3.append(np.linalg.norm(spec(terms[:, 4:].sum(1)), axis=-1))
    return np.concatenate(norms), np.concatenate(m3)


class DepthFeatureDNO(CraigSulemDNO):
    """The paper model with one more surface feature, the finite-depth Hilbert transform tanh(h|D|) H eta."""

    @nn.compact
    def __call__(self, inputs: jnp.ndarray, depth: jnp.ndarray, *, return_baseline: bool = False):
        batch_size, grid_size, _ = inputs.shape
        clipped_log_depth = jnp.minimum(depth, jnp.log(self.h_clip_max))
        eta_norm, xi_norm = inputs[..., 0], inputs[..., 1]
        xi_phys = xi_norm * self.xi_scale
        baseline = self._linear_baseline(xi_norm, depth) + self._g1_baseline(eta_norm, xi_norm, depth)
        k_arr = (2.0 * jnp.pi / self.domain_length) * jnp.arange(grid_size // 2 + 1, dtype=eta_norm.dtype)
        k_op = k_arr[None, :]
        eta_hat = jnp.fft.rfft(eta_norm, axis=-1)
        hilbert = -1j * jnp.sign(k_arr).astype(eta_hat.dtype)[None, :]
        symbols = (1j * k_op, -(k_op ** 2), jnp.sqrt(k_op), hilbert,
                   hilbert * jnp.tanh(jnp.exp(clipped_log_depth).astype(k_op.dtype) * k_op))
        derivatives = [jnp.fft.irfft(symbol * eta_hat, n=grid_size, axis=-1) for symbol in symbols]
        eta_features = jnp.stack([eta_norm ** p for p in range(1, self.n_polys + 1)] + derivatives, axis=-1)
        eta_features = eta_features / jnp.asarray(self.surface_feature_scales, dtype=eta_features.dtype)
        eta_features = nn.gelu(nn.Dense(self.width // 2, name="eta_feat_proj", use_bias=False)(eta_features))
        context = nn.Dense(self.surface_context_width, name="eta_context_in", use_bias=False)(eta_features)
        context_k, context_log_h = jnp.broadcast_arrays(k_op, clipped_log_depth)
        conditioning = jnp.stack((jnp.log1p(context_k), context_log_h, jnp.tanh(jnp.exp(context_log_h) * context_k)),
                                 axis=-1)
        context_hidden = nn.tanh(nn.Dense(self.surface_context_width, name="eta_context_hidden")(conditioning))
        context_multiplier = 0.1 * nn.tanh(nn.Dense(self.surface_context_width, name="eta_context_out")(context_hidden))
        context = jnp.fft.irfft(context_multiplier * jnp.fft.rfft(context, axis=1), n=grid_size, axis=1)
        eta_features = eta_features + nn.Dense(self.width // 2, name="eta_context_expand", use_bias=False)(context)
        eta_features = nn.gelu(nn.Dense(self.width // 2, name="eta_feat_mix", use_bias=False)(eta_features))
        eta_features = eta_features * jnp.tanh(eta_features)
        correction = jnp.zeros((batch_size, grid_size), dtype=xi_phys.dtype)
        nested_surface = eta_norm / self.surface_feature_scales[0]
        for block_idx in range(self.n_blocks):
            correction = correction + CraigSulemBlock(
                n_branches=self.latent, domain_length=self.domain_length, h_clip_max=self.h_clip_max,
                mult_hidden=self.mult_hidden, nested=block_idx >= self.n_blocks - self.nested_blocks,
                name=f"cs_block_{block_idx}",
            )(eta_features, xi_phys, clipped_log_depth, eta_norm=nested_surface)
        correction = correction / float(self.n_blocks * self.latent) ** 0.5 / self.target_scale
        prediction = (baseline + correction)[..., None]
        return (prediction, baseline[..., None]) if return_baseline else prediction


scales = list(config["cs_surface_feature_scales"])
if variant == "depthfeat":
    eta_n = fit["eta"] / config["eta_scale"]
    hk = np.tanh(np.minimum(fit["depth"], 5.0)[:, None] * k[None])
    field = np.fft.irfft(-1j * np.sign(k)[None] * hk * np.fft.rfft(eta_n, axis=-1), n=nx, axis=-1)
    scales.append(float(np.sqrt(np.mean(field**2))))
kwargs = dict(width=config["width"], surface_feature_scales=tuple(scales), n_blocks=config["n_blocks"],
              latent=8 if variant == "latent8" else config["latent"],
              nested_blocks=2 if variant == "nested2" else config["cs_nested_blocks"], n_polys=config["cs_n_polys"],
              surface_context_width=config["cs_surface_context_width"], mult_hidden=config["cs_mult_hidden"],
              domain_length=config["domain_length"], xi_scale=config["xi_scale"], eta_scale=config["eta_scale"],
              target_scale=config["target_scale"])
model = (DepthFeatureDNO if variant == "depthfeat" else CraigSulemDNO)(**kwargs)
feature_scale = np.asarray(stats["feature_absmax"], dtype=np.float32).reshape(1, 1, 2)
target_scale = float(stats["target_absmax"])


def tensors(data: dict[str, np.ndarray]) -> tuple[jax.Array, ...]:
    inputs = (np.stack((data["eta"], data["xi"]), -1) / feature_scale).astype(np.float32)
    return (jnp.asarray(inputs), jnp.asarray(np.log(data["depth"])[:, None], dtype=jnp.float32),
            jnp.asarray(data["gxi"] / target_scale, dtype=jnp.float32))


fit_t, held_t = tensors(fit), tensors(held)
data_mask = jnp.asarray(k <= 128)[None, :]
params = model.init(jax.random.PRNGKey(0), fit_t[0][:2], fit_t[1][:2])["params"]
if variant == "init60":
    from solver.evals.model_rollout import load_run  # noqa: E402

    params = load_run(ROOT / "outputs/c27_nested_b16_jonswap_slope_20261114", checkpoint="best_weight_ema",
                      checkpoint_dir=ROOT / "outputs/jonswap_slope_panel_20261114/retrain_ckpts/epoch60").params
schedule = optax.warmup_cosine_decay_schedule(0.0, peak_lr, 200, steps, peak_lr / 100)
optimizer = optax.adamw(schedule, b1=0.9, b2=0.99, weight_decay=0.0)
opt_state = optimizer.init(params)


def per_row(params: dict, inputs: jax.Array, depth: jax.Array, target: jax.Array) -> jax.Array:
    error = jnp.fft.rfft(model.apply({"params": params}, inputs, depth)[..., 0] - target, axis=-1)
    norm = jnp.fft.rfft(target, axis=-1)
    return (jnp.sqrt(jnp.sum(jnp.abs(jnp.where(data_mask, error, 0)) ** 2, -1))
            / jax.lax.stop_gradient(jnp.sqrt(jnp.sum(jnp.abs(jnp.where(data_mask, norm, 0)) ** 2, -1))))


@jax.jit
def step(params: dict, opt_state: optax.OptState, index: jax.Array) -> tuple:
    batch = jax.random.choice(jax.random.PRNGKey(index), fit_t[0].shape[0], (batch_size,), replace=False)
    loss, grads = jax.value_and_grad(lambda p: jnp.mean(per_row(p, *(t[batch] for t in fit_t))))(params)
    updates, opt_state = optimizer.update(grads, opt_state, params)
    return optax.apply_updates(params, updates), opt_state, loss


def evaluate(params: dict, t: tuple[jax.Array, ...], data: dict[str, np.ndarray], R: np.ndarray) -> float:
    rel = np.concatenate([np.asarray(per_row(params, *(x[s] for x in t))) for s in np.array_split(np.arange(t[0].shape[0]), 16)])
    gnorm = np.linalg.norm(np.fft.rfft(data["gxi"], axis=-1)[..., k <= 128], axis=-1)
    return float(np.exp(np.mean(np.log(rel * gnorm / R))))


R_fit, m3_fit = reference(fit)
R_held, m3_held = reference(held)
geo = lambda x: float(np.exp(np.mean(np.log(x))))  # noqa: E731
print(f"{family} {regime_name} {variant} step 0: error/|G-G0-G1| fitted {evaluate(params, fit_t, fit, R_fit):.4f} "
      f"held-out {evaluate(params, held_t, held, R_held):.4f} (M3 {geo(m3_fit / R_fit):.4f} / {geo(m3_held / R_held):.4f})",
      flush=True)
started = time.perf_counter()
for index in range(steps):
    params, opt_state, loss = step(params, opt_state, jnp.asarray(index))
    if (index + 1) % (steps // 4) == 0:
        print(f"{family} {regime_name} {variant} step {index + 1}: loss {float(loss):.2e}, error/|G-G0-G1| fitted "
              f"{evaluate(params, fit_t, fit, R_fit):.4f} held-out {evaluate(params, held_t, held, R_held):.4f} "
              f"(M3 {geo(m3_fit / R_fit):.4f} / {geo(m3_held / R_held):.4f}); {time.perf_counter() - started:.0f} s",
              flush=True)
