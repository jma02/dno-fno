"""Which steep JONSWAP/TMA seas survive the dataset's rejection rules? Reads scripts/jonswap_steep_regime_survey.py output.

Acceptance by peak-steepness bin and direction, then by the per-direction spectral RMS slope
s = (H_s / 4) sqrt(sum_k f_k k^2) sqrt(max(r, 1 - r)) (f_k: the resolved spectrum's energy fractions, r: right-moving
fraction), which ranks rejection better than k_p H_s / 2 and does not depend on gamma, and acceptance of the seas past
0.08 under caps on s.

    uv run --no-sync scripts/jonswap_steep_regime_analysis.py outputs/jonswap_steep_regime_survey_20261112/seed{1,2}
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solver.gen_data.jonswap_tma import JonswapTmaParameters, ResolvedBand, jonswap_tma_spectrum  # noqa: E402
from solver.gen_data.pipeline.trajectory_config import PAPER_ROLLOUT_NUMERICS  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("surveys", type=Path, nargs="+")
args = parser.parse_args()
runs = [np.load(path / "survey.npz") for path in args.surveys]
edges = runs[0]["edges"]
d = {key: np.concatenate([run[key] for run in runs]) for key in runs[0].files if key != "edges"}
ok = d["stage"] == "accepted"
r, eps, gamma = d["right_moving_fraction"], d["peak_steepness"], d["peak_enhancement"]
numerics = PAPER_ROLLOUT_NUMERICS["jonswap_tma"]
band = ResolvedBand(numerics.length, numerics.target_maximum_wavenumber)
spectra = [jonswap_tma_spectrum(JonswapTmaParameters(*(float(d[f][i]) for f in JonswapTmaParameters._fields)), band=band)
           for i in range(ok.size)]
slope = d["significant_height"] / 4.0 * np.sqrt([np.sum(s.energy_fractions * s.wavenumbers ** 2) for s in spectra])
slope *= np.sqrt(np.maximum(r, 1.0 - r))
print(f"{ok.size} seas, {ok.sum()} accepted")
print("k_p H_s / 2 bin   two-way   one-way   gamma 1   gamma 3.3   gamma 5")
for b, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
    members = d["steepness_bin"] == b
    print(f"({low:.2f}, {high:.2f}]  " + "  ".join(f"{ok[members & m].sum():3d}/{(members & m).sum():3d}" for m in
                                              (r == 0.5, r != 0.5, gamma == 1.0, gamma == 3.3, gamma == 5.0)))
for name, measure in (("k_p H_s / 2", eps), ("per-direction RMS slope", slope)):
    ranks = np.argsort(np.argsort(measure))
    auc = (ranks[~ok].sum() - (~ok).sum() * ((~ok).sum() - 1) / 2) / ((~ok).sum() * ok.sum())
    print(f"AUC of {name} for rejection: {auc:.3f}")
print("per-direction RMS slope of seas with k_p H_s / 2 <= 0.08: 50/90/99/100%",
      np.round(np.quantile(slope[eps <= 0.08], [0.5, 0.9, 0.99, 1.0]), 4))
quantiles = np.quantile(slope, np.linspace(0.0, 1.0, 11))
for low, high in zip(quantiles[:-1], quantiles[1:]):
    members = (slope > low) & (slope <= high)
    print(f"slope ({low:.4f}, {high:.4f}]: accepted {ok[members].sum()}/{members.sum()}")
for cap in (0.060, 0.065, 0.070):
    kept = (eps > 0.08) & (slope <= cap)
    print(f"seas past 0.08 with slope <= {cap:.3f}: {kept.sum()}, accepted {ok[kept].sum()} ({100 * ok[kept].mean():.0f}%), "
          f"two-way {(kept & (r == 0.5)).sum()}, largest k_p H_s / 2 accepted {eps[kept & ok].max():.3f}")
