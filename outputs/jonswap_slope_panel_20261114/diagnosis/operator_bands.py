"""One-step G(eta)xi error on the panel truth states, per case and per wavenumber band, CPU.

Truth is CS M6 pad 8 (the reference operator). Fields are compared on the solver's filtered band (k <= 128). Bands are
relative to each case's spectral centroid k_c of eta(0): low k < k_c/2, peak k_c/2..3k_c/2, high >= 3k_c/2.
Saves error spectra (frames, cases, modes) for CS M2-M5 and each model.

    uv run --no-sync outputs/jonswap_slope_panel_20261114/diagnosis/operator_bands.py FAMILY
"""
import os
import sys
from pathlib import Path

os.environ["JAX_PLATFORMS"] = "cpu"
ROOT = Path("/home/johnma/dno-fno")
sys.path.insert(0, str(ROOT))
import jax  # noqa: E402
import numpy as np  # noqa: E402

from solver.evals.model_rollout import build_predict_gxi_batched, load_run  # noqa: E402
from solver.solvers.dno_series_jax import dno_series_eval  # noqa: E402

jax.config.update("jax_enable_x64", True)
family = sys.argv[1]
P = ROOT / "outputs/jonswap_slope_panel_20261114"
FRAMES = np.arange(0, 251, 10)
with np.load(P / f"reference_four_T200/{family}_trajs.npz") as saved:
    eta, xi = (saved[key][FRAMES] for key in ("truth_eta", "truth_xi"))
    depth = saved["depths"]
nf, nc, nx = eta.shape
k = np.arange(nx // 2 + 1, dtype=float)
keep = k <= 0.25 * (nx // 2)
spectrum = lambda field: np.fft.rfft(field, axis=-1)[..., keep] / nx  # noqa: E731
terms = np.stack([np.asarray(dno_series_eval(eta[f], xi[f], k, depth[:, None], order=6, pad_factor=8, return_terms=True))
                  for f in range(nf)])  # (frames, cases, 7, nx)
truth = spectrum(terms.sum(axis=2))
errors = {f"M{m}": spectrum(terms[:, :, :m + 1].sum(axis=2)) - truth for m in range(2, 6)}
runs = {"retrain60": ("c27_nested_b16_jonswap_slope_20261114", "retrain_ckpts/epoch60"),
        "w3_12": ("c27_nested_b16_jonswap_slope_counterprop_w3_scratch_20261120", "w3scratch_ckpts/epoch12"),
        "new8": ("c27_nested_b16_kernel_dataset_20261121", "kernelds_ckpts/epoch8")}
for name, (run, checkpoint) in runs.items():
    if not (ROOT / "outputs" / run).exists():
        print(f"skip {name}: no run dir {run}", flush=True)
        continue
    predict = build_predict_gxi_batched(load_run(ROOT / "outputs" / run, checkpoint="best_weight_ema",
                                                 checkpoint_dir=P / checkpoint))
    log_depth = np.log(depth)
    errors[name] = spectrum(np.stack([np.asarray(predict(eta[f], xi[f], log_depth)) for f in range(nf)])) - truth
    print(f"{name} evaluated", flush=True)
power = np.abs(np.fft.rfft(eta[0], axis=-1)) ** 2
power[:, 0] = 0
centroid = (power * k).sum(-1) / power.sum(-1)
np.savez(P / f"diagnosis/operator_bands_{family}.npz", frames=FRAMES, truth=truth, centroid=centroid,
         eta_hat=spectrum(eta), xi_hat=spectrum(xi), remainder=spectrum(terms[:, :, 2:].sum(axis=2)),
         g2=spectrum(terms[:, :, 2]), **{f"error_{name}": value for name, value in errors.items()})
print("saved", flush=True)
