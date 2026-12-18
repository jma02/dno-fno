"""Shared inputs for the two paper figure styles."""
import json
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "outputs"
TEST_PANEL = DATA / "test_panel_s004_128_T200"
FOCUSED = DATA / "focused_test_panel_32_T50"
HUMP = DATA / "hump_shallow_test_panel_32_T200"
TAG = "s004_c45_had0_normuon_fb_d384_e10_f32"


def tanaka_translation_case() -> tuple[int, float, np.ndarray, np.ndarray, np.ndarray]:
    """Read the single-crest M6 reference from the Ada timing cases."""
    case_id = 3686647
    with np.load(DATA / "steep_stokes_figures_20261105/reference_T200/tanaka_trajs.npz") as data:
        i, = np.flatnonzero(data["simulation_ids"] == case_id)
        return (case_id, float(data["depths"][i]), data["times"],
                data["truth_eta"][:, i].copy(), data["truth_xi"][0, i].copy())


def test_histories(families: tuple[tuple[str, str], ...], panel: Path = TEST_PANEL) -> dict[str, np.ndarray]:
    """Read the per-family archives produced by the panel scorer."""
    data = {}
    for family, _ in families:
        with np.load(panel / f"{family}_histories.npz") as histories:
            data.update(histories)
    return data


def test_errors(family: str, panel: Path = TEST_PANEL, *, model: str = TAG) -> np.ndarray:
    """Terminal errors for M1 through M5 and the epoch-10 EMA, with failed rollouts masked."""
    with np.load(panel / f"{family}_histories.npz") as histories:
        keys = [f"{family}_{method}" for method in (1, 2, 3, 4, 5, model)]
        return np.stack([np.where(histories[f"{key}_valid"], histories[key][-1], np.nan) for key in keys])


def median_case(family: str) -> int:
    """Select the upper median by surrogate error at T=200."""
    errors = test_errors(family)[-1]
    return int(np.argsort(errors)[len(errors) // 2])


def runtime_seconds(timing: dict[str, Any], family: str) -> dict[str, float]:
    """Median of the warm single-rollout timings for each method."""
    if timing["batch_size"] != 1:
        raise ValueError(f"{family} requires single-rollout timings")
    model_method, = timing["neural_runs"]
    methods = timing["families"][family]["methods"]
    return {"model" if name == model_method else name.split("_")[0]: float(np.median(record["seconds"]))
            for name, record in methods.items()}


def terminal_errors(family: str, classical: Path, learned: Path) -> np.ndarray:
    """Per-case surface errors, ordered M1 through M5, then the surrogate."""
    sweep = json.loads((classical / f"{family}.json").read_text())["orders"]
    model = json.loads((learned / f"{family}.json").read_text())["orders"]["hero"]
    records = [sweep[str(m)] for m in range(1, 6)] + [model]
    return np.asarray([record["terminal_eta_errors"] for record in records], dtype=float)


def held_out_panels() -> list[tuple[str, dict[str, float], np.ndarray, tuple[float, float]]]:
    """Use the same isolated Ada benchmark for both horizons, in ms per 1,000 steps."""
    runs = []
    for family in ("stokes", "tanaka", "benjamin_feir", "jonswap_tma"):
        path = DATA / "ada_e10_timing_T200_exact_w128" / f"ada_{family}.json"
        timing = json.loads(path.read_text())
        steps = timing["families"][family]["steps"]
        runs.append({m: s * 1e6 / steps for m, s in runtime_seconds(timing, family).items()})
    costs = {m: float(np.median([run[m] for run in runs])) for m in runs[0]}
    panels = []
    for panel, family, title in (
        (FOCUSED, "focused", "Focused wave groups, $T=50$"),
        (HUMP, "hump", "Shallow-water humps, $T=200$"),
    ):
        errors = terminal_errors(family, panel / "classical_optimized", panel / TAG)
        panels.append((title, costs, errors, (50, 190)))
    return panels


def profile_cases(family: str) -> dict[str, int]:
    """Largest crest relative to initial Hs per depth, or upper median terminal error for humps."""
    if family == "hump":
        model = json.loads((HUMP / TAG / "hump.json").read_text())["orders"]["hero"]
        errors = model["terminal_eta_errors"]
        return {"shallow": int(np.argsort(errors)[len(errors) // 2])}
    source = json.loads((FOCUSED / "focused_summary.json").read_text())["evaluation_source"]
    groups = np.asarray(source["selected_parameter_group_ids"])
    with np.load(FOCUSED / "focused_trajs.npz") as saved:
        eta = saved["truth_eta"]
    peaks = eta.max(axis=(0, 2)) / (4 * eta[0].std(axis=1))
    cases = {}
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        cases[str(group)] = int(members[peaks[members].argmax()])
    return cases


def profile_snapshots(
    family: str, *, compact: bool = False,
) -> dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]]:
    """Saved times, M6 surfaces and epoch-10 predictions per depth group."""
    panel = FOCUSED if family == "focused" else HUMP
    source = json.loads((panel / f"{family}_summary.json").read_text())["evaluation_source"]
    snapshots = {}
    with np.load(panel / f"{family}_trajs.npz") as saved, np.load(panel / TAG / f"{family}_profiles.npz") as cache:
        times, truth = saved["times"], saved["truth_eta"]
        for group, case in profile_cases(family).items():
            case_id = int(saved["simulation_ids"][case])
            params = source["cases_by_simulation_id"][str(case_id)]
            params["case_id"] = case_id
            if family == "focused":
                crest = int(truth[:, case].max(axis=1).argmax())
                params["crest_t"] = times[crest]
                ratio = truth[crest, case].max() / (4 * truth[0, case].std())
                params["crest_note"] = (
                    rf"M6 reaches ${ratio:.2f}$ times the initial $H_s$, "
                    rf"the highest ratio among the 16 cases in this depth range through $T=50$."
                )
                frames = [0, 50, crest, -1] if compact else [0, 25, 50, 75, crest, -1]
            else:
                # At t=2.4 both outgoing crests are still clear of the periodic boundary.
                frames = [0, 3, 50, -1] if compact else [0, 5, 15, 50, 150, -1]
            snapshots[group] = params, times[frames], truth[frames, case], cache[group][frames]
    return snapshots
