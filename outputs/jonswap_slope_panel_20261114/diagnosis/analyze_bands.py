"""Summaries of operator_bands_<family>.npz and counterfactual_<family>_<tag>.npz by regime and wavenumber band.

    uv run --no-sync outputs/jonswap_slope_panel_20261114/diagnosis/analyze_bands.py FAMILY [COUNTERFACTUAL_TAG]
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

family = sys.argv[1]
P = Path("/home/johnma/dno-fno/outputs/jonswap_slope_panel_20261114")
A = Path("/home/johnma/dno-fno/outputs/paper_dataset_jonswap_slope_20261114/arrays")
with np.load(P / f"reference_four_T200/{family}_trajs.npz") as saved:
    ids = saved["simulation_ids"]
if family == "jonswap_tma":
    groups = json.load(open(P / "reference_T200/jonswap_tma_summary.json"))["evaluation_source"]["selected_parameter_group_ids"]
    regime = [("two" if "right_0p5" in g else "one") + "-way " + g.split("__")[0] for g in groups]
else:
    sid = np.load(A / "simulation_id.npy", mmap_mode="r")
    lo, hi = int(np.searchsorted(sid, ids.min())), int(np.searchsorted(sid, ids.max(), side="right"))
    s, g = np.asarray(sid[lo:hi]), np.asarray(np.load(A / "parameter_group_id.npy", mmap_mode="r")[lo:hi])
    groups = [str(g[np.flatnonzero(s == i)[0]]) for i in ids]
    regime = []
    for group in groups:
        m = re.fullmatch(r"(main|steep)_m(\d)_q(\d)", group)
        two = 0 < int(m[3]) < int(m[2])
        regime.append(("two" if two else "one") + f"-way {m[1]}")
regime = np.array(regime)
geo = lambda x: float(np.exp(np.mean(np.log(x))))  # noqa: E731

d = np.load(P / f"diagnosis/operator_bands_{family}.npz")
truth, centroid = d["truth"], d["centroid"]
modes = np.arange(truth.shape[-1])
bands = {"low": modes[None] < 0.5 * centroid[:, None],
         "peak": (modes[None] >= 0.5 * centroid[:, None]) & (modes[None] < 1.5 * centroid[:, None]),
         "high": modes[None] >= 1.5 * centroid[:, None]}
names = [key.removeprefix("error_") for key in d.files if key.startswith("error_")]
norm = np.linalg.norm(truth, axis=-1)  # (frames, cases)
relative = {name: np.linalg.norm(d[f"error_{name}"], axis=-1) / norm for name in names}
case_error = {name: np.exp(np.mean(np.log(value), axis=0)) for name, value in relative.items()}  # per case
print(f"== {family}: one-step relative G error on truth states (geomean over 26 frames, then cases)")
print(f"{'regime':18s} n  " + "  ".join(f"{n:>9s}" for n in names) + "   model/M3 for " + ", ".join(names[4:]))
for r in sorted(set(regime)):
    sel = regime == r
    print(f"{r:18s} {sel.sum():2d} " + "  ".join(f"{geo(case_error[n][sel]):9.2e}" for n in names)
          + "   " + "  ".join(f"{geo(case_error[n][sel] / case_error['M3'][sel]):5.2f}" for n in names[4:]))
print("\nError energy share by band (low / peak / high), mean over frames and cases, and band error / remainder")
remainder = d["remainder"]
for r in sorted(set(regime)):
    sel = regime == r
    line = f"{r:18s}"
    for n in ["M3"] + names[4:]:
        energy = np.abs(d[f"error_{n}"][:, sel]) ** 2
        share = [float((energy * bands[b][sel][None]).sum() / energy.sum()) for b in bands]
        line += f"  {n}: " + "/".join(f"{x:.2f}" for x in share)
    print(line)
for r in sorted(set(regime)):
    sel = regime == r
    line = f"{r:18s} err/G2+ in band"
    for n in ["M3"] + names[4:]:
        parts = []
        for b in bands:
            mask = bands[b][sel][None]
            e = np.sqrt((np.abs(d[f"error_{n}"][:, sel]) ** 2 * mask).sum(-1))
            t = np.sqrt((np.abs(remainder[:, sel]) ** 2 * mask).sum(-1))
            parts.append(geo(np.maximum(e, 1e-300) / np.maximum(t, 1e-300)))
        line += f"  {n}: " + "/".join(f"{x:.3f}" for x in parts)
    print(line)

if len(sys.argv) > 2:
    c = {key: value for tag in sys.argv[2:] for key, value in np.load(P / f"diagnosis/counterfactual_{family}_{tag}.npz").items()}
    configs = [key for key in c if key != "centroid"]
    print(f"\nCounterfactual T = 200 eta error / M3 rollout (geomean), {' '.join(sys.argv[2:])}: " + ", ".join(configs))
    m3 = c["M3"][-1]
    for r in sorted(set(regime)) + ["all"]:
        sel = regime == r if r != "all" else np.ones(regime.size, bool)
        print(f"{r:18s} {sel.sum():2d}  " + "  ".join(f"{k}: {geo(c[k][-1][sel] / m3[sel]):6.2f}" for k in configs))
    print("Fraction of the net's log error removed by fixing a band (geomean over cases): "
          + ", ".join(f"{k}: {1 - geo(c[k][-1] / c['net'][-1]):+.2f}" for k in configs if k not in ("net", "M3")))
