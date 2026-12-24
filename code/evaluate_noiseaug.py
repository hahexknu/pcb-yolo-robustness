"""Evaluate training-time noise augmentation and its combination with inference denoising."""

from __future__ import annotations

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
from evaluate_denoise import BASE_SETS, OUTPUT as DENOISE_OUTPUT
from evaluate_severity import OUTPUT as SEVERITY_OUTPUT
from prepare_severity import dataset_yamls
from train_nano import EXPERIMENT, SEEDS


OUTPUT = EXPERIMENT / "benchmark" / "eval_noiseaug"
RUNS = EXPERIMENT / "benchmark" / "runs_noiseaug"
ENHANCED = {f"{name}_noiseaug": stem for name, stem in MODELS.items()}
FILTERED = ("clean_gaussian3", "noise_gaussian3")


def add_stats(row, field, values):
    row[f"{field}_mean"] = mean(values)
    row[f"{field}_sd"] = stdev(values)


def summarize(index, conditions):
    accuracy = []
    for model in MODELS:
        for condition in conditions:
            summary = {"model": model, "condition": condition, "n_seeds": len(SEEDS)}
            reference = "clean_gaussian3" if condition in FILTERED else "clean"
            for label, use_retention in (
                ("map50_95", False),
                ("retention_percent", True),
            ):
                values = []
                for variant in (model, f"{model}_noiseaug"):
                    scores = [
                        index[variant, seed, condition]["map50_95"] for seed in SEEDS
                    ]
                    if use_retention:
                        scores = [
                            100 * score / index[variant, seed, reference]["map50_95"]
                            for seed, score in zip(SEEDS, scores, strict=True)
                        ]
                    values.append(scores)
                baseline, augmented = values
                add_stats(summary, f"{label}_baseline", baseline)
                add_stats(summary, f"{label}_noiseaug", augmented)
                add_stats(
                    summary,
                    f"{label}_delta",
                    [
                        after - before
                        for before, after in zip(baseline, augmented, strict=True)
                    ],
                )
            accuracy.append(summary)
    return accuracy


def denoise_comparison(index):
    records = []
    for model in MODELS:
        for seed in SEEDS:
            maps = {
                (variant, case): index[name, seed, case]["map50_95"]
                for variant, name in (("base", model), ("aug", f"{model}_noiseaug"))
                for case in ("clean", "noise", *FILTERED)
            }
            baseline_clean = maps["base", "clean"]
            baseline_noise = maps["base", "noise"]
            baseline_filter = maps["base", "noise_gaussian3"] - baseline_noise
            aug_gain = maps["aug", "noise"] - baseline_noise
            aug_filter = maps["aug", "noise_gaussian3"] - maps["aug", "noise"]
            baseline_loss = baseline_clean - baseline_noise
            if baseline_loss <= 0:
                raise RuntimeError(
                    f"Cannot compute recovery for {model} seed {seed}: baseline loss is not positive."
                )
            records.append(
                {
                    "model": model,
                    "seed": seed,
                    **{
                        f"{variant}_{case}_map50_95": value
                        for (variant, case), value in maps.items()
                    },
                    "training_noiseaug_gain": aug_gain,
                    "training_noiseaug_loss_recovery_percent": 100
                    * aug_gain
                    / baseline_loss,
                    "baseline_filter_gain": baseline_filter,
                    "noiseaug_filter_gain": aug_filter,
                    "filter_gain_change_after_noiseaug": aug_filter - baseline_filter,
                    "combined_gain_over_unfiltered_baseline": aug_gain + aug_filter,
                    "clean_change_after_noiseaug": maps["aug", "clean"]
                    - baseline_clean,
                    "clean_filter_change_after_noiseaug": maps["aug", "clean_gaussian3"]
                    - maps["aug", "clean"],
                }
            )
    summaries = []
    for model in MODELS:
        group = [row for row in records if row["model"] == model]
        summary = {"model": model, "n_seeds": len(group)}
        for field in group[0]:
            if field not in {"model", "seed"}:
                add_stats(summary, field, [row[field] for row in group])
        summaries.append(summary)
    return records, summaries


def main() -> None:
    graded = dataset_yamls()
    datasets = {name: graded[name] for name in ("clean", "noise_s05", "noise_s10")}
    datasets["noise"] = BASE_SETS / "noise" / "dataset.yaml"
    datasets.update(
        {
            name: DENOISE_OUTPUT / "filtered_sets" / name / "dataset.yaml"
            for name in FILTERED
        }
    )
    baseline_jobs = build_jobs(datasets, OUTPUT)
    training_jobs = build_jobs(datasets, OUTPUT, runs=RUNS, models=ENHANCED)
    model_factory, runtime = validator_runtime()
    config_path = RUNS / "noise_aug_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))

    with evaluation_lock(OUTPUT):
        baseline = []
        provenance = []
        for job in baseline_jobs:
            if job.condition in FILTERED:
                source = DENOISE_OUTPUT
            elif job.condition in {"clean", "noise"}:
                source = TABLE_I_OUTPUT
            else:
                source = SEVERITY_OUTPUT
            record = read_record(job, runtime, source)
            if record is None:
                raise RuntimeError(
                    f"Missing same-protocol baseline record for {job.tag} in {source}."
                )
            baseline.append(record)
            provenance.append(file_identity(source / "records" / job.record_path.name))

        print(
            f"Matched {len(baseline)} baseline records. Evaluating {len(training_jobs)} augmented checkpoints/conditions.",
            flush=True,
        )
        run_jobs(training_jobs, model_factory, runtime)
        enhanced = [read_record(job, runtime) for job in training_jobs]
        if any(record is None for record in enhanced):
            raise RuntimeError(
                "The noise-augmentation evaluation matrix is incomplete."
            )
        index = export_metrics(baseline + enhanced, OUTPUT)
        write_csv(OUTPUT / "accuracy_summary.csv", summarize(index, datasets))
        paired, summary = denoise_comparison(index)
        write_csv(OUTPUT / "denoise_comparison_by_seed.csv", paired)
        write_csv(OUTPUT / "denoise_comparison_summary.csv", summary)
        with atomic_text(OUTPUT / "protocol.json") as file:
            json.dump(
                {
                    "runtime": runtime,
                    "validator": VAL_ARGS,
                    "seeds": SEEDS,
                    "training_augmentation": config,
                    "training_augmentation_source": file_identity(config_path),
                    "datasets": {
                        case: file_identity(path) for case, path in datasets.items()
                    },
                    "baseline_records": provenance,
                    "retention_reference": {
                        case: "clean_gaussian3" if case in FILTERED else "clean"
                        for case in datasets
                    },
                },
                file,
                indent=2,
                allow_nan=False,
            )
        print(
            f"Saved the paired noise augmentation and denoising results in {OUTPUT}.",
            flush=True,
        )


if __name__ == "__main__":
    main()
