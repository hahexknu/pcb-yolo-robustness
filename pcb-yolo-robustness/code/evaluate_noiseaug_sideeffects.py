"""Check whether training-time noise augmentation hurts blur or illumination robustness.

Evaluates the nine noise-augmented checkpoints (runs_noiseaug, seeds 0-2) with the exact
baseline validator protocol (evaluate_baseline.VAL_ARGS) on graded horizontal blur
k = 3..11, graded illumination alpha = 0.40..1.60 and the Table I mixed-illumination set.
Baseline numbers are read, never recomputed, from eval_severity / eval_table_i records;
augmented Clean is reused from eval_noiseaug. Everything is written to
experiment/benchmark/eval_noiseaug_sideeffects.
"""

from __future__ import annotations

import argparse
import json
from statistics import mean, stdev

from evaluate_baseline import (
    MODELS,
    OUTPUT as TABLE_I_OUTPUT,
    VAL_ARGS,
    atomic_text,
    build_jobs,
    evaluation_lock,
    export_metrics,
    file_identity,
    read_record,
    run_jobs,
    validator_runtime,
    write_csv,
)
from evaluate_noiseaug import ENHANCED, OUTPUT as NOISEAUG_OUTPUT, RUNS
from evaluate_severity import OUTPUT as SEVERITY_OUTPUT, RETENTION_CUTOFF
from prepare_severity import LEVELS, dataset_yamls
from train_nano import EXPERIMENT, SEEDS

OUTPUT = EXPERIMENT / "benchmark" / "eval_noiseaug_sideeffects"
MIXED = "illumination"  # Table I mixed-illumination set


def datasets():
    graded = dataset_yamls()
    names = ["clean"] + [c for _, c in LEVELS["blur"] if c != "clean"] + [c for _, c in LEVELS["illumination"] if c != "clean"]
    sets = {name: graded[name] for name in names}
    sets[MIXED] = EXPERIMENT / "robust_sets" / "illumination" / "dataset.yaml"
    return sets


def curve_points():
    points = []
    for disturbance in ("blur", "illumination"):
        points += [(disturbance, level, cond) for level, cond in sorted(LEVELS[disturbance])]
    points.append(("mixed_illumination", "", MIXED))
    return points


def stats(row, field, values):
    row[f"{field}_mean"] = mean(values)
    row[f"{field}_sd"] = stdev(values)


def summarize(index):
    rows = []
    for disturbance, level, cond in curve_points():
        for model in MODELS:
            row = {"disturbance": disturbance, "level": level, "condition": cond, "model": model, "n_seeds": len(SEEDS)}
            for field in ("map50_95", "retention_percent"):
                base = [index[model, s, cond][field] for s in SEEDS]
                aug = [index[f"{model}_noiseaug", s, cond][field] for s in SEEDS]
                stats(row, f"{field}_baseline", base)
                stats(row, f"{field}_noiseaug", aug)
                stats(row, f"{field}_delta", [a - b for a, b in zip(aug, base, strict=True)])
            rows.append(row)
    return rows


def thresholds(summary):
    rows = []
    for variant in ("baseline", "noiseaug"):
        for disturbance in ("blur", "illumination"):
            for model in MODELS:
                curve = [r for r in summary if r["disturbance"] == disturbance and r["model"] == model]
                if disturbance == "illumination":
                    branches = {
                        "darkening": sorted((r for r in curve if r["level"] <= 1.0), key=lambda r: -r["level"]),
                        "brightening": sorted((r for r in curve if r["level"] >= 1.0), key=lambda r: r["level"]),
                    }
                else:
                    branches = {"increasing": sorted(curve, key=lambda r: r["level"])}
                ret = f"retention_percent_{variant}_mean"
                for direction, branch in branches.items():
                    pairs = list(zip(branch, branch[1:]))
                    hit = next((p for p in pairs if p[1][ret] < RETENTION_CUTOFF), None)
                    rows.append({
                        "variant": variant,
                        "disturbance": disturbance,
                        "direction": direction,
                        "model": model,
                        "retention_cutoff_percent": RETENTION_CUTOFF,
                        "last_tested_level_before_crossing": hit[0]["level"] if hit else "",
                        "first_tested_level_below_cutoff": hit[1]["level"] if hit else "",
                        "retention_percent_before_crossing": hit[0][ret] if hit else "",
                        "retention_percent_after_crossing": hit[1][ret] if hit else "",
                        "retention_percent_at_extreme": branch[-1][ret],
                    })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Evaluate only YOLOv8n_noiseaug seed 0 at blur k=3.")
    args = parser.parse_args()
    sets = datasets()
    base_jobs = build_jobs(sets, OUTPUT)
    aug_jobs = build_jobs(sets, OUTPUT, runs=RUNS, models=ENHANCED)
    model_factory, runtime = validator_runtime()

    with evaluation_lock(OUTPUT):
        baseline, provenance = [], []
        for job in base_jobs:
            sources = (TABLE_I_OUTPUT,) if job.condition == MIXED else (SEVERITY_OUTPUT, TABLE_I_OUTPUT)
            record = next((r for src in sources if (r := read_record(job, runtime, src)) is not None), None)
            if record is None:
                raise RuntimeError(f"Missing same-protocol baseline record for {job.tag}.")
            baseline.append(record)
            provenance.append(record["inputs"]["weight"]["path"] + " | " + record["inputs"]["data_yaml"]["path"])

        selected = aug_jobs
        if args.smoke_test:
            selected = [j for j in aug_jobs if read_record(j, runtime, NOISEAUG_OUTPUT) is not None]
            selected.append(next(j for j in aug_jobs if j.tag == "YOLOv8n_noiseaug_s0_blur_k03"))
        run_jobs(selected, model_factory, runtime, reuse_output=NOISEAUG_OUTPUT)
        enhanced = [r for j in aug_jobs if (r := read_record(j, runtime)) is not None]
        print(f"Baseline records matched: {len(baseline)}; augmented records: {len(enhanced)}/{len(aug_jobs)}", flush=True)
        if len(enhanced) != len(aug_jobs):
            return

        index = export_metrics(baseline + enhanced, OUTPUT)
        summary = summarize(index)
        write_csv(OUTPUT / "sideeffect_summary.csv", summary)
        write_csv(OUTPUT / "thresholds.csv", thresholds(summary))
        with atomic_text(OUTPUT / "protocol.json") as file:
            json.dump({
                "runtime": runtime,
                "validator": VAL_ARGS,
                "seeds": SEEDS,
                "datasets": {c: file_identity(p) for c, p in sets.items()},
                "baseline_sources": [str(SEVERITY_OUTPUT), str(TABLE_I_OUTPUT)],
                "augmented_clean_source": str(NOISEAUG_OUTPUT),
                "retention_reference": "each variant's own Clean mAP50-95 for the same seed",
                "baseline_records": provenance,
            }, file, indent=2, allow_nan=False)
        print(f"Saved side-effect evaluation under {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
