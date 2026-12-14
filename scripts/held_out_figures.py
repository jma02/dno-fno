"""Shared inputs for the two paper figure styles."""
import json
from pathlib import Path
from typing import Any

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "outputs"
FOCUSED = DATA / "focused_horizon_32"
HUMP = DATA / "hump_shallow_test_panel_32_T200"
TAG = "s004_c45_had0_normuon_fb_d384_e10_f32"


def runtime_samples(timing: dict[str, Any], family: str, classical: Path, learned: Path,
                    endpoint: str) -> tuple[dict[str, float], np.ndarray]:
    """Median wall times and per-case surface errors, ordered M1 through M6, then the surrogate."""
    if timing["batch_size"] != 1:
        raise ValueError(f"{family} requires single-rollout timings")
    model_method, = timing["neural_runs"]
    methods = timing["families"][family]["methods"]
    seconds = {"model" if name == model_method else name.split("_")[0]: float(np.median(record["seconds"]))
               for name, record in methods.items()}
    sweep = json.loads((classical / f"{family}.json").read_text())["orders"]
    model = json.loads((learned / f"{family}.json").read_text())["orders"]["hero"]
    records = [sweep[str(m)] for m in range(1, 7)] + [model]
    return seconds, np.asarray([record[f"{endpoint}_eta_errors"] for record in records], dtype=float)


def focused_panels(timings: Path = FOCUSED / "ada_timings", classical: Path = FOCUSED / "classical_optimized",
                   learned: Path = FOCUSED / TAG) -> list[tuple[str, dict[str, float], np.ndarray, tuple[float, float]]]:
    summary = json.loads((FOCUSED / "focused_summary.json").read_text())
    source = summary["evaluation_source"]
    groups = np.asarray(source["selected_parameter_group_ids"])
    crest_times = np.array([source["cases_by_simulation_id"][str(i)]["crest_t"] for i in range(len(groups))])
    panels = []
    for endpoint in ("terminal", "crest"):
        for name, depth in (("finite", "Finite depth"), ("deep", "Deep water")):
            path = timings / f"{name}_{endpoint}.json"
            members = groups == name
            horizon = summary["tmax"] if endpoint == "terminal" else np.median(crest_times[members])
            timing = json.loads(path.read_text())
            if not np.isclose(timing["families"]["focused"]["horizon"], horizon):
                raise ValueError(f"{path} requires timings to T={horizon:g}")
            title = f"{depth}, $T={horizon:g}$" if endpoint == "terminal" else f"{depth}, highest M6 crest"
            limits = (0.2, 1.04) if endpoint == "terminal" else (0.3, 1.55)
            seconds, samples = runtime_samples(timing, "focused", classical, learned, endpoint)
            panels.append((title, seconds, samples[:, members], limits))
    return panels


def profile_cases(family: str) -> dict[str, int]:
    """Upper median by whole-surface error at the M6 crest time or at T=200 for humps."""
    panel = FOCUSED if family == "focused" else HUMP
    source = json.loads((panel / f"{family}_summary.json").read_text())["evaluation_source"]
    groups = np.asarray(source["selected_parameter_group_ids"])
    metric = "crest_eta_errors" if family == "focused" else "terminal_eta_errors"
    errors = np.asarray(json.loads((panel / TAG / f"{family}.json").read_text())["orders"]["hero"][metric])
    cases = {}
    for group in np.unique(groups):
        members = np.flatnonzero(groups == group)
        cases[str(group)] = int(members[np.argsort(errors[members])[len(members) // 2]])
    return cases


def profile_snapshots(family: str) -> dict[str, tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]]:
    """Six matching times, M6 surfaces and epoch-10 predictions per depth group."""
    focused = family == "focused"
    panel = FOCUSED if focused else HUMP
    source = json.loads((panel / f"{family}_summary.json").read_text())["evaluation_source"]
    snapshots = {}
    with np.load(panel / f"{family}_trajs.npz") as saved:
        times, truth = saved["times"], saved["truth_eta"]
        end = len(times) - 1
        for group, case in profile_cases(family).items():
            case_id = int(saved["simulation_ids"][case])
            params = source["cases_by_simulation_id"][str(case_id)]
            params["case_id"] = case_id
            if focused:
                frames = np.linspace(0, end, 5).round().astype(int).tolist()
                crest = int(saved["crest_frame"][case])
                if crest in frames:
                    frames[frames.index(crest)] = end - 1
                frames.append(crest)
                t = np.append(times[frames[:-1]], params["crest_t"])
                ref = np.vstack([truth[frames[:-1], case], saved["crest_eta"][case]])
                pred = np.load(panel / TAG / "eta.npy", mmap_mode="r")[frames, case]
                order = np.argsort(t)
                snapshots[group] = params, t[order], ref[order], pred[order]
            else:
                frames = [0, 5, 15, 50, 150, end]
                with np.load(panel / TAG / "hump_profiles.npz") as cache:
                    snapshots[group] = params, times[frames], truth[frames, case], cache[group][frames]
    return snapshots
