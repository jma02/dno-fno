"""Evaluate an MLP correction on 32 isolated Tanaka waves and plot translation error.

Run from the repository root: python -m scripts.mlp_tangent_experiment RUN_DIR --gpu 0.
Use --plot-only to regenerate the figure from saved CPU arrays.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

from scripts.analyze_rollout_translation_decomposition import (
    compute_eta_alignment, compute_field_metrics,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--figure", type=Path, default=Path("final-paper-plots/mlp_tangent_experiment"))
    args = parser.parse_args()
    destination = args.run_dir.resolve() / "tangent_experiment"
    archive_path = destination / "rollouts.npz"
    summary_path = destination / "summary.json"
    os.environ["JAX_PLATFORMS"] = "cpu" if args.plot_only else "cuda"
    if not args.plot_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
        import jax
        import jax.numpy as jnp

        from solver.evals.eval_suite import (
            IC, FamilyConfig, _write_json, compute_metrics, surrogate_rollout_batched, truth_rollout_batched,
        )
        from solver.evals.model_rollout import build_predict_gxi_batched, load_run

        loaded = load_run(args.run_dir, checkpoint="weight_ema")
        dataset = Path(loaded.config["dataset"]).resolve()
        data = {name: np.load(dataset / f"{name}.npy", mmap_mode="r") for name in (
            "eta", "xi", "depth", "family_id", "dataset_split", "frame_index",
            "simulation_id", "parameter_group_id", "x",
        )}
        groups = ("main_m1_q0", "main_m1_q1", "steep_m1_q0", "steep_m1_q1")
        eligible = (data["family_id"] == 2) & (data["dataset_split"] == "test") & (data["frame_index"] == 0)
        selected = []
        for group in groups:
            rows = np.flatnonzero(eligible & (data["parameter_group_id"] == group))
            if rows.size < 8:
                raise ValueError(f"{group} has only {rows.size} held-out initial conditions")
            selected.extend(rows[((np.arange(8) + 0.5) * rows.size / 8).astype(int)])
        rows = np.asarray(selected)
        x = np.asarray(data["x"], dtype=np.float64)
        nx, length = x.size, float((x[1] - x[0]) * x.size)
        depths = np.asarray(data["depth"][rows], dtype=np.float64)
        ics = [IC(np.asarray(data["eta"][row], dtype=np.float64),
                  np.asarray(data["xi"][row], dtype=np.float64), float(depth),
                  int(data["simulation_id"][row])) for row, depth in zip(rows, depths, strict=True)]
        cfg = FamilyConfig(family_id=2, dt=0.8, tmax=200.0, substeps=80)
        times = np.linspace(0.0, cfg.tmax, 251)
        predict = build_predict_gxi_batched(loaded, center_xi=True)
        results: dict[str, dict[str, np.ndarray]] = {}
        timing: dict[str, float] = {}
        for method in ("truth", "pred"):
            chunks: dict[str, list[np.ndarray]] = {name: [] for name in ("eta", "xi", "gxi")}
            timing[method] = 0.0
            for start in range(0, len(ics), args.batch_size):
                chunk = ics[start:start + args.batch_size]
                print(f"{method}: cases {start + 1}–{start + len(chunk)}/{len(ics)}", flush=True)
                result = (truth_rollout_batched(chunk, jnp.asarray(times), nx, length, cfg)
                          if method == "truth" else
                          surrogate_rollout_batched(chunk, jnp.asarray(times), nx, length, cfg, predict))
                for name in chunks:
                    chunks[name].append(np.asarray(result[name]))
                timing[method] += float(result["wall_s"])
            results[method] = {name: np.concatenate(parts, axis=1) for name, parts in chunks.items()}
        truth, pred = results["truth"], results["pred"]
        metrics = compute_metrics(truth, pred, times, length)
        metric_arrays = metrics.pop("_arrays")
        truth_nonpositive = np.any(truth["eta"] + depths[None, :, None] <= 0, axis=(0, 2))
        pred_nonpositive = np.any(pred["eta"] + depths[None, :, None] <= 0, axis=(0, 2))
        truth_valid = metric_arrays["truth_valid"] & ~truth_nonpositive
        completed = truth_valid & ~metric_arrays["model_nonfinite_any"] & ~pred_nonpositive
        shift, _, _ = compute_eta_alignment(truth["eta"], pred["eta"], length, progress=True)
        alignment = compute_field_metrics(truth["eta"], pred["eta"], shift, length, center=False)
        destination.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(archive_path, allow_pickle=False, times=times, x=x, length=length, depths=depths,
                            simulation_ids=data["simulation_id"][rows], dataset_rows=rows,
                            parameter_groups=data["parameter_group_id"][rows], shift=shift,
                            truth_valid=truth_valid, completed=completed, **alignment,
                            **{f"{method}_{name}": value for method, fields in results.items()
                               for name, value in fields.items()})
        summary = {
            "epoch": loaded.epoch, "checkpoint": "weight_ema", "dataset": str(dataset),
            "hidden_width": loaded.config["width"], "hidden_layers": loaded.config["n_blocks"],
            "parameters": sum(leaf.size for leaf in jax.tree_util.tree_leaves(loaded.params)),
            "selection": "Eight mid-quantiles per isolated Tanaka parameter group, before evaluation",
            "simulation_ids": data["simulation_id"][rows].tolist(), "groups": list(groups),
            "attempted": len(ics), "reference_invalid": int(np.sum(~truth_valid)),
            "reference_nonpositive_depth": int(np.sum(truth_nonpositive)),
            "prediction_nonfinite": int(np.sum(metric_arrays["model_nonfinite_any"])),
            "prediction_nonpositive_depth": int(np.sum(pred_nonpositive)),
            "completed_reference_valid": int(np.sum(completed)),
            "reference_energy_drift_tolerance": metrics["truth_drift_tol"],
            "max_reference_energy_drift": np.max(np.abs(metric_arrays["energy_drift_truth"]), axis=0).tolist(),
            "internal_dt": 0.01, "saved_dt": cfg.dt, "final_time": cfg.tmax,
            "reference_order": 6, "reference_padding": 8, "implicit_iterations": 4,
            "filter_fraction": cfg.filter_fraction, "center_xi": True, "wall_seconds": timing,
        }
        _write_json(summary_path, summary)
    else:
        from solver.evals.eval_suite import _write_json

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "final-paper-plots"))
    from matplotlib.ticker import MaxNLocator
    from style import BLUE, GRID, INK_2, ORANGE, TEXT_WIDTH, plt

    summary = json.loads(summary_path.read_text())
    with np.load(archive_path) as archive:
        times, x = archive["times"], archive["x"]
        completed, length = archive["completed"], float(archive["length"])
        raw, aligned = archive["raw_relative_error"], archive["aligned_relative_error"]
        fraction = archive["signed_squared_error_removed"].copy()
        fraction[raw <= 1e-12] = np.nan
        summary["terminal_raw_percent"] = (100 * raw[-1]).tolist()
        summary["terminal_aligned_percent"] = (100 * aligned[-1]).tolist()
        summary["terminal_squared_error_removed_percent"] = (100 * fraction[-1]).tolist()
        # The median-error case on the whole domain, and its crest enlarged with the alignment shift s marked and the
        # MLP profile moved back by s.
        indices = np.flatnonzero(completed)
        representative = int(indices[np.argmin(np.abs(raw[-1, completed] - np.median(raw[-1, completed])))])
        ref, predicted = archive["truth_eta"][-1, representative], archive["pred_eta"][-1, representative]
        shift = float(archive["shift"][-1, representative])
        moved = np.interp(x, x - shift, predicted, period=length)
        summary["representative_simulation_id"] = int(archive["simulation_ids"][representative])
        for key, values in (("raw", raw), ("aligned", aligned), ("squared_error_removed", fraction)):
            summary[f"terminal_{key}_median_percent"] = float(100 * np.nanmedian(values[-1, completed]))
            summary[f"terminal_{key}_iqr_percent"] = (100 * np.nanquantile(values[-1, completed], [.25, .75])).tolist()
        fig, (whole, crest) = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 2.1), width_ratios=(1.75, 1))
        fig.subplots_adjust(left=0.075, right=0.985, bottom=0.19, top=0.86, wspace=0.18)
        peak = float(x[np.argmax(ref)])
        window = (peak - 0.42, peak + 0.42)
        for ax in (whole, crest):
            ax.axhline(0, color=GRID, lw=0.6, zorder=0)
            ax.plot(x, ref, color=INK_2, label="M6 reference")
            ax.plot(x, predicted, color=BLUE, label="MLP rollout")
            ax.set_xlabel(r"$x$", labelpad=1)
        crest.plot(x, moved, color=ORANGE, ls=(0, (1.2, 1.6)), lw=1.3, label=r"MLP moved back by $s$")
        top = 1.06 * float(max(ref.max(), predicted.max()))
        whole.axvspan(*window, color=GRID, alpha=0.45, lw=0, zorder=0)
        whole.set_xticks(np.linspace(0, length, 5), [r"$0$", r"$\pi/2$", r"$\pi$", r"$3\pi/2$", r"$2\pi$"])
        whole.set(xlim=(0, length), ylim=(-0.06 * top, 1.12 * top))
        whole.set_ylabel(r"$\eta$", labelpad=2)
        whole.set_title(rf"Isolated Tanaka wave at $t = {times[-1]:g}$", loc="left", pad=3)
        whole.text(1, 1, rf"$h = {archive['depths'][representative]:.3g}$", transform=whole.transAxes,
                   ha="right", va="bottom", color=INK_2, fontsize=7.5)
        for profile, color in ((ref, INK_2), (predicted, BLUE)):
            crest.vlines(x[np.argmax(profile)], 0, profile.max(), color=color, lw=0.6, ls=(0, (2, 2)))
        crest.set(xlim=window, ylim=(0.25 * top, 1.04 * top))
        crest.set_title(rf"Crest, shift $s = {abs(shift):.3f}$", loc="left", pad=3)
        crest.yaxis.set_major_locator(MaxNLocator(3))
        whole.legend(*crest.get_legend_handles_labels(), loc="upper right", handlelength=1.8)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(args.figure.with_suffix(f".{extension}"))
    plt.close(fig)
    _write_json(summary_path, summary)
    print(json.dumps({key: value for key, value in summary.items() if key.endswith("median_percent")
                      or key in ("attempted", "reference_invalid", "prediction_nonfinite", "completed_reference_valid")}, indent=2))
