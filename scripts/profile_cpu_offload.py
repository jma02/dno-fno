"""Plot the saved GPU-only versus CPU-offloaded G0+G1 timing and trace."""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/hero_speed_20261019/cpu_offload_profile")
    args = parser.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    report = json.loads((args.output / "timing.json").read_text())
    with gzip.open(next((args.output / "trace").rglob("*.trace.json.gz")), "rt") as stream:
        events = json.load(stream)["traceEvents"]
    gpu_pids = {event["pid"] for event in events if event.get("name") == "process_name"
                and "GPU" in event.get("args", {}).get("name", "")}
    scopes = {event["name"].removeprefix("offload/"): event for event in events
              if event.get("ph") == "X" and event.get("name") in ("offload/all_gpu", "offload/cpu_overlap")}
    timeline_limit = max(scope["dur"] for scope in scopes.values()) * 1.02
    copy_names = {"MemcpyH2D", "MemcpyD2H", "MemcpyD2D"}
    labels = {"all_gpu": "All GPU", "cpu_overlap": "GPU + CPU G₀+G₁"}
    colors = {"dispatch": "#4c78a8", "wait": "#b8c0cc", "transfer": "#dd8452",
              "cpu": "#8c6bb1", "gpu": "#17867b", "copy": "#d54f57"}
    phases = {
        "native_dispatch": ("dispatch", "GPU call"), "prepare_dispatch": ("dispatch", "Prepare"),
        "thread_dispatch": ("dispatch", "Submit"), "correction_dispatch": ("dispatch", "Correction"),
        "worker_wait": ("wait", "Waiting for CPU worker"), "join_dispatch": ("dispatch", "Join"),
        "final_wait": ("wait", "Final wait"), "d2h_dispatch": ("transfer", "D→H dispatch"),
        "cpu_compute_wait": ("cpu", "CPU + wait"), "h2d_dispatch": ("transfer", "H→D dispatch"),
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.spines.left": False})
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.6), gridspec_kw={"height_ratios": (1, 1.7, 1.7)})
    fig.subplots_adjust(left=0.18, right=0.96, bottom=0.15, top=0.85, hspace=0.72)
    fig.suptitle("One DNO evaluation: GPU vs CPU offload", x=0.18, ha="left", fontsize=19, y=0.98)
    fig.text(0.18, 0.94, "RTX 6000 Ada  ·  Hero epoch 37 EMA  ·  1 state × 1024 points", color="#58616d")
    clean = report["clean_us"]
    axes[0].barh((1, 0), (clean["all_gpu"], clean["cpu_overlap"]), height=0.48,
                 color=(colors["gpu"], colors["transfer"]))
    for row, mode in ((1, "all_gpu"), (0, "cpu_overlap")):
        axes[0].text(clean[mode] + 8, row, f"{clean[mode]:.1f} µs", va="center")
    axes[0].set(yticks=(1, 0), yticklabels=tuple(labels.values()), xlim=(0, max(clean.values()) * 1.22),
                xlabel="Synchronized latency (µs)", ylim=(-0.55, 1.55))
    axes[0].set_title("Unprofiled measurement", loc="left", fontsize=12, pad=10)
    axes[0].text(1, 1.12, f"CPU offload: {clean['cpu_overlap'] / clean['all_gpu']:.2f}× longer",
                 transform=axes[0].transAxes, ha="right", color="#58616d")
    analysis = {"clean_us": clean, "profiled_calls": {}}
    for ax, mode in zip(axes[1:], labels, strict=True):
        scope = scopes[mode]
        start, duration = scope["ts"], scope["dur"]
        selected = [event for event in events if event.get("ph") == "X" and "dur" in event
                    and start <= event["ts"] < start + duration]
        gpu_events = [event for event in selected if event["pid"] in gpu_pids]
        main_stream = next(event["tid"] for event in gpu_events if "field_inverse_kernel" in event["name"])
        host_events = [event for event in selected if event["name"].removeprefix("offload/") in phases
                       and event["name"].startswith("offload/")]
        rows = {"host": 3, "worker": 2, "gpu": 1, "copy": 0} if mode == "cpu_overlap" else {
            "host": 3, "gpu": 2, "baseline": 1, "copy": 0}
        for event in host_events:
            name = event["name"].removeprefix("offload/")
            category, label = phases[name]
            row = rows["host"] if event["tid"] == scope["tid"] else rows["worker"]
            left, width = event["ts"] - start, event["dur"]
            ax.broken_barh([(left, width)], (row - 0.25, 0.5), facecolors=colors[category])
            if width / timeline_limit > 0.065:
                ax.text(left + width / 2, row, label, ha="center", va="center", fontsize=8,
                        color="#27313d" if category == "wait" else "white")
        for event in gpu_events:
            copy = event["name"] in copy_names
            row = rows["copy"] if copy else rows["gpu"]
            if not copy and mode == "all_gpu" and event["tid"] != main_stream:
                row = rows["baseline"]
            ax.broken_barh([(event["ts"] - start, event["dur"])], (row - 0.25, 0.5),
                          facecolors=colors["copy" if copy else "gpu"])
        ylabels = ("Host calls / waits", "CPU worker calls / waits", "GPU kernels", "Device copies") if mode == "cpu_overlap" else (
            "Host calls / waits", "GPU main stream", "GPU G₁ stream", "Device copies")
        ax.set(yticks=(3, 2, 1, 0), yticklabels=ylabels, xlim=(0, timeline_limit), ylim=(-0.6, 3.6),
               xlabel="Time from call start (µs; instrumented)")
        ax.set_title(f"Instrumented timeline — {labels[mode]}", loc="left", fontsize=12, pad=12)
        ax.text(1, 1.07, f"{duration:.1f} µs", transform=ax.transAxes, ha="right", color="#58616d")
        ax.axvline(duration, color="#7b8794", linestyle=":", linewidth=1)
        analysis["profiled_calls"][mode] = {
            "elapsed_us": duration,
            "host_scopes": {event["name"]: {"start_us": event["ts"] - start, "duration_us": event["dur"]}
                            for event in host_events},
            "gpu_kernel_count": sum(event["name"] not in copy_names for event in gpu_events),
            "gpu_copy_events": [{"name": event["name"], "start_us": event["ts"] - start,
                                 "duration_us": event["dur"]} for event in gpu_events
                                if event["name"] in copy_names],
        }
    for ax in axes:
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#e8ebef", linewidth=0.7)
        ax.set_axisbelow(True)
    fig.legend([Patch(facecolor=colors[key]) for key in ("dispatch", "wait", "transfer", "cpu", "gpu", "copy")],
               ("Host dispatch", "Host wait", "Transfer dispatch", "CPU call + ready wait", "GPU kernels", "Device copies"),
               loc="lower center", bbox_to_anchor=(0.57, 0.015), ncol=3, frameon=False, fontsize=9)
    output = ROOT / "paper-plots/figures/gpu-vs-cpu-offload-profile"
    for extension in ("png", "pdf"):
        fig.savefig(output.with_suffix("." + extension), dpi=200, facecolor="white")
    plt.close(fig)
    (args.output / "analysis.json").write_text(json.dumps(analysis, indent=2) + "\n")
    print(output.with_suffix(".png"), flush=True)
