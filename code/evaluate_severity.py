"""Evaluate all nine nano checkpoints over the specified disturbance levels and plot three curves."""

from __future__ import annotations

import argparse
from math import ceil, floor
from pathlib import Path
from statistics import mean, stdev

from evaluate_baseline import (
    MODELS,
    OUTPUT as TABLE_I_OUTPUT,
    build_jobs,
    evaluation_lock,
    export_metrics,
    read_record,
    run_jobs,
    validator_runtime,
    write_csv,
)
from prepare_severity import LEVELS, dataset_yamls
from train_nano import EXPERIMENT, SEEDS


OUTPUT = EXPERIMENT / "benchmark" / "eval_severity"
RETENTION_CUTOFF = 90.0
AXIS_LABELS = {
    "noise": "Gaussian noise σ (8-bit intensity)",
    "blur": "Horizontal motion blur kernel k (px)",
    "illumination": "Illumination gain α",
}


def summarize(index: dict) -> list[dict]:
    rows = []
    for disturbance, points in LEVELS.items():
        for level, condition in sorted(points):
            for model in MODELS:
                results = [index[model, seed, condition] for seed in SEEDS]
                maps = [r["map50_95"] for r in results]
                retentions = [r["retention_percent"] for r in results]
                rows.append({
                    "disturbance": disturbance,
                    "level": level,
                    "condition": condition,
                    "model": model,
                    "n_seeds": len(SEEDS),
                    "map50_95_mean": mean(maps),
                    "map50_95_sd": stdev(maps),
                    "retention_percent_mean": mean(retentions),
                    "retention_percent_sd": stdev(retentions),
                })
    return rows


def threshold_rows(summary: list[dict]) -> list[dict]:
    rows = []
    for disturbance in LEVELS:
        for model in MODELS:
            curve = [r for r in summary if r["disturbance"] == disturbance and r["model"] == model]
            if disturbance == "illumination":
                branches = {
                    "darkening": sorted((r for r in curve if r["level"] <= 1.0), key=lambda r: -r["level"]),
                    "brightening": sorted((r for r in curve if r["level"] >= 1.0), key=lambda r: r["level"]),
                }
            else:
                branches = {"increasing": sorted(curve, key=lambda r: r["level"])}

            for direction, branch in branches.items():
                intervals = list(zip(branch, branch[1:]))
                crossing = next((pair for pair in intervals if pair[1]["retention_percent_mean"] < RETENTION_CUTOFF), None)
                start, end = max(intervals, key=lambda pair: pair[0]["map50_95_mean"] - pair[1]["map50_95_mean"])
                drop = start["map50_95_mean"] - end["map50_95_mean"]
                rows.append({
                    "disturbance": disturbance,
                    "direction": direction,
                    "model": model,
                    "retention_cutoff_percent": RETENTION_CUTOFF,
                    "last_tested_level_before_crossing": crossing[0]["level"] if crossing else "",
                    "first_tested_level_below_cutoff": crossing[1]["level"] if crossing else "",
                    "retention_percent_before_crossing": crossing[0]["retention_percent_mean"] if crossing else "",
                    "retention_percent_after_crossing": crossing[1]["retention_percent_mean"] if crossing else "",
                    "largest_map_drop_from_level": start["level"] if drop > 0 else "",
                    "largest_map_drop_to_level": end["level"] if drop > 0 else "",
                    "largest_adjacent_map_drop": max(0.0, drop),
                })
    return rows


def plot_curves(summary: list[dict], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    styles = (("#0072B2", "o"), ("#D55E00", "s"), ("#009E73", "^"))
    y_min = min(0.0, floor(100 * min(r["map50_95_mean"] - r["map50_95_sd"] for r in summary)) / 100)
    y_max = ceil(10 * max(r["map50_95_mean"] + r["map50_95_sd"] for r in summary)) / 10
    output.mkdir(parents=True, exist_ok=True)
    for disturbance, axis_label in AXIS_LABELS.items():
        figure, axis = plt.subplots(figsize=(4.4, 3.2), layout="constrained")
        for model, (color, marker) in zip(MODELS, styles, strict=True):
            points = [r for r in summary if r["disturbance"] == disturbance and r["model"] == model]
            axis.errorbar(
                [r["level"] for r in points],
                [r["map50_95_mean"] for r in points],
                yerr=[r["map50_95_sd"] for r in points],
                color=color, marker=marker, capsize=2.5, markersize=4, linewidth=1.3, label=model,
            )
        ticks = sorted(level for level, _ in LEVELS[disturbance])
        axis.set_xticks(ticks, [f"{x:.2f}" if disturbance == "illumination" else f"{x:g}" for x in ticks])
        axis.set(xlabel=axis_label, ylabel="mAP50–95", ylim=(y_min, y_max))
        axis.grid(axis="y", alpha=0.25)
        axis.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncols=3, frameon=False, fontsize=8)
        figure.savefig(output / f"severity_{disturbance}.png", dpi=300)
        figure.savefig(output / f"severity_{disturbance}.pdf")
        plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Evaluate just YOLOv8n seed 0 at blur k=3.")
    args = parser.parse_args()
    jobs = build_jobs(dataset_yamls(), OUTPUT)
    model_factory, runtime = validator_runtime()

    with evaluation_lock(OUTPUT):
        selected = jobs
        if args.smoke_test:
            selected = [job for job in jobs if read_record(job, runtime, TABLE_I_OUTPUT) is not None]
            selected.append(next(job for job in jobs if job.tag == "YOLOv8n_s0_blur_k03"))
        run_jobs(selected, model_factory, runtime, reuse_output=TABLE_I_OUTPUT)
        records = [record for job in jobs if (record := read_record(job, runtime)) is not None]
        index = export_metrics(records, OUTPUT)
        if len(records) == len(jobs):
            summary = summarize(index)
            write_csv(OUTPUT / "severity_summary.csv", summary)
            write_csv(OUTPUT / "thresholds.csv", threshold_rows(summary))
            plot_curves(summary, OUTPUT / "figures")
        print(f"Saved {len(records)}/{len(jobs)} severity evaluations under {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
