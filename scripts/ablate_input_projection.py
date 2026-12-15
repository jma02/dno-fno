"""Train one fresh FB384 epoch and compare with the unprojected FP64 G0 control."""
import json
import os

import numpy as np

from ablate_g0_precision import paired
from carbs_screens import OUTPUTS, PANELS, errors, screen
from score_pointwise_test import score_pointwise
from solver.gen_data.pipeline.types import DatasetSplit, PhysicalFamilyId

CONTROL = OUTPUTS / "fb384_g0_precision" / "fp64"
OUT = OUTPUTS / "fb384_projected"
RUN = OUT / "epoch1"


if __name__ == "__main__":
    screen(RUN, int(os.environ["CUDA_VISIBLE_DEVICES"]), json.loads((CONTROL / "config.json").read_text()))
    score_pointwise(RUN, DatasetSplit.VALIDATION, OUT / "pointwise")

    header = ("| Family | N | Finite | Paired | Mean | Median | p95 | Geomean / M3 | Projected / control | Projected wins |\n"
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    lines = ["# FB384 input projection, one-epoch EMA", "",
             "Pairs show the FP64 G0 control followed by the projected run. "
             "Ratios are geometric means of paired relative L2 errors on finite cases.", "",
             "## Surface elevation at T=200", "", header]
    for key, (panel, families) in PANELS.items():
        for family in families:
            path = f"{family}.json"
            lines.append(paired(f"{key} {family}", errors(CONTROL / key / path, "hero"),
                                errors(RUN / key / path, "hero"), errors(panel / "classical" / path, "3")))

    with (np.load(CONTROL.parent / "pointwise_fp64/paired.npz") as control,
          np.load(OUT / "pointwise/paired.npz") as projected):
        np.testing.assert_array_equal(control["rows"], projected["rows"])
        family_ids, m3 = control["family"], control["m3"]
        for metric, title in (("learned", "Shared FP64 baseline"), ("training", "Each run's training arithmetic")):
            lines.extend(["", f"## {title} on validation snapshots through mode 384", "", header])
            a, b = control[metric], projected[metric]
            for group in PhysicalFamilyId:
                mask = family_ids == group
                lines.append(paired(group.name.lower(), a[mask], b[mask], m3[mask]))
            lines.append(paired("All validation snapshots", a, b, m3))
    report = "\n".join(lines) + "\n"
    (OUT / "comparison.md").write_text(report)
    print(report)
