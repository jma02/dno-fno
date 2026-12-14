"""Append a disjoint extension to a scored test panel and recompute the pooled statistics."""
import argparse
import json
from pathlib import Path

import numpy as np

from score_test_panel import FAMILIES, summarize

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--family", choices=FAMILIES, required=True)
parser.add_argument("--base", type=Path, required=True)
parser.add_argument("--extra", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
family = args.family
args.output.mkdir(parents=True, exist_ok=True)

with (np.load(args.base / f"{family}_trajs.npz") as base,
      np.load(args.extra / f"{family}_trajs.npz") as extra):
    times = base["times"]
    np.testing.assert_array_equal(times, extra["times"])
    ids = np.concatenate([base["simulation_ids"], extra["simulation_ids"]])
    if np.unique(ids).size != ids.size:
        raise ValueError(f"Repeated simulation in combined {family} panel")
    depths = np.concatenate([base["depths"], extra["depths"]])
    protocol = json.loads(str(base["truth_protocol_json"]))
    protocol.update(simulation_ids=ids.tolist(), depths=depths.tolist())
    np.savez(args.output / f"{family}_trajs.npz", allow_pickle=False, times=times, depths=depths, simulation_ids=ids,
             truth_valid=np.concatenate([base["truth_valid"], extra["truth_valid"]]),
             truth_protocol_json=json.dumps(protocol, sort_keys=True, separators=(",", ":")),
             **{name: np.concatenate([base[name], extra[name]], axis=1)
                for name in ("truth_eta", "truth_xi", "truth_gxi", "energy_drift_truth")})

with (np.load(args.base / f"{family}_histories.npz") as base,
      np.load(args.extra / f"{family}_histories.npz") as extra):
    np.testing.assert_array_equal(times, base["times"])
    np.testing.assert_array_equal(times, extra["times"])
    histories = {k: np.concatenate([base[k], extra[k]], axis=-1) for k in base.files if k != "times"}
    np.savez_compressed(args.output / f"{family}_histories.npz", allow_pickle=False, times=times, **histories)

summary, added = (json.loads((panel / f"{family}_summary.json").read_text()) for panel in (args.base, args.extra))
summary["evaluation_source"]["selected_parameter_group_ids"] += added["evaluation_source"]["selected_parameter_group_ids"]
for field in ("truth_wall_s", "n_ics_selected", "truth_invalid_simulation_ids"):
    summary[field] += added[field]
(args.output / f"{family}_summary.json").write_text(json.dumps(summary, indent=1))
report = summarize(args.output, family)
(args.output / f"{family}_scores.md").write_text(report)
print(report)
