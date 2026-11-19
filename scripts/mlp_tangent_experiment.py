"""Evaluate an MLP correction on 32 isolated Tanaka waves and plot translation error.

Run from the repository root: python -m scripts.mlp_tangent_experiment RUN_DIR --gpu 0.
Use --plot-only to regenerate the figure from saved CPU arrays.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from scripts.analyze_rollout_translation_decomposition import (
    aligned_fields, compute_eta_alignment, compute_field_metrics,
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

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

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
        plt.rcParams.update({"font.size": 9, "axes.titlesize": 10})
        fig = plt.figure(figsize=(7.0, 5.2), layout="constrained")
        grid = fig.add_gridspec(2, 2)
        axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.18)
        if np.any(completed):
            for values, label, color in ((raw, "MLP rollout", "#d95f02"),
                                         (aligned, "After translation alignment", "#147d92")):
                q = 100 * np.quantile(values[:, completed], [0.25, 0.5, 0.75], axis=1)
                axes[0].plot(times[1:], q[1, 1:], label=label, color=color)
                axes[0].fill_between(times[1:], q[0, 1:], q[2, 1:], color=color, alpha=0.18)
            q = 100 * np.nanquantile(fraction[1:, completed], [0.25, 0.5, 0.75], axis=1)
            axes[1].plot(times[1:], q[1], color="#147d92")
            axes[1].fill_between(times[1:], q[0], q[2], color="#147d92", alpha=0.18)
            indices = np.flatnonzero(completed)
            representative = int(indices[np.argmin(np.abs(raw[-1, completed] - np.median(raw[-1, completed])))])
            ref, predicted = archive["truth_eta"][-1, representative], archive["pred_eta"][-1, representative]
            shifted = aligned_fields(predicted[None], archive["shift"][-1, representative:representative + 1], length)[0]
            centered_x = (x - x[np.argmax(ref)] + length / 2) % length - length / 2
            order = np.argsort(centered_x)
            for values, label, color, style in ((ref, "M6 reference", "#4c5359", "-"),
                                               (predicted, "MLP rollout", "#d95f02", "-"),
                                               (shifted, "Aligned MLP", "#147d92", "--")):
                axes[2].plot(centered_x[order], values[order], label=label, color=color, linestyle=style)
            half_width = min(length / 2, max(8 * archive["depths"][representative],
                                           1.3 * abs(float(archive["shift"][-1, representative]))))
            axes[2].set_xlim(-half_width, half_width)
            axes[2].legend(frameon=False, fontsize=8)
            summary["representative_simulation_id"] = int(archive["simulation_ids"][representative])
            for key, values in (("raw", raw), ("aligned", aligned), ("squared_error_removed", fraction)):
                summary[f"terminal_{key}_median_percent"] = float(100 * np.nanmedian(values[-1, completed]))
                summary[f"terminal_{key}_iqr_percent"] = (100 * np.nanquantile(values[-1, completed], [.25, .75])).tolist()
            axes[0].legend(frameon=False, fontsize=8)
        else:
            for ax in axes:
                ax.text(.5, .5, "No complete valid rollout", ha="center", transform=ax.transAxes)
        axes[0].set(xlabel="Time", ylabel="Relative surface error (%)", xlim=(0, times[-1]),
                    yscale="log", title="Before and after alignment")
        axes[1].set(xlabel="Time", ylabel="Squared error removed (%)", xlim=(0, times[-1]),
                    ylim=(0, 100), title="Error removed by translation")
        axes[2].set(xlabel="Distance from reference crest", ylabel="Surface elevation", title=f"Representative profile at T = {times[-1]:g}")
        fig.suptitle("Isolated Tanaka waves", fontsize=11)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(args.figure.with_suffix(f".{extension}"), dpi=200)
    plt.close(fig)
    _write_json(summary_path, summary)
    print(json.dumps({key: value for key, value in summary.items() if key.endswith("median_percent")
                      or key in ("attempted", "reference_invalid", "prediction_nonfinite", "completed_reference_valid")}, indent=2))
