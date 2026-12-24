"""Compare three nano–large pairs across the shared sigma=5 and sigma=10 realizations."""

from __future__ import annotations

import json
from pathlib import Path

from evaluate_baseline import (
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
from evaluate_noise_replicates import (
    OUTPUT as NANO_REPLICATES,
    REALIZATIONS,
    condition_name,
)
from evaluate_scale import (
    ACCURACY_FIELDS,
    LARGE_MODELS,
    LARGE_RUNS,
    MODEL_PAIRS,
    OUTPUT as SCALE_OUTPUT,
    pair_summary,
)
from evaluate_severity import OUTPUT as SEVERITY_OUTPUT
from train_nano import EXPERIMENT, SEEDS


OUTPUT = EXPERIMENT / "benchmark" / "eval_noise_replicates_scale"
SIGMAS = (5, 10)


def summarize(index, conditions):
    summary = pair_summary(index, ACCURACY_FIELDS, [(c,) for c in conditions])
    for row in summary:
        row["sigma"], row["realization"] = conditions[row["condition"]]

    ranges = []
    for nano, large in MODEL_PAIRS:
        family = nano[:-1]
        for sigma in SIGMAS:
            group = [
                row
                for row in summary
                if row["family"] == family and row["sigma"] == sigma
            ]
            comparisons = {
                field: [
                    index[large, seed, condition_name(sigma, realization)][field]
                    - index[nano, seed, condition_name(sigma, realization)][field]
                    for realization in REALIZATIONS
                    for seed in SEEDS
                ]
                for field in ACCURACY_FIELDS
            }
            result = {
                "family": family,
                "sigma": sigma,
                "n_realizations": len(REALIZATIONS),
                "seed_pairs_per_realization": len(SEEDS),
            }
            for field, differences in comparisons.items():
                mean_differences = [
                    row[f"{field}_delta_l_minus_n_mean"] for row in group
                ]
                result[f"{field}_min_of_paired_seed_means"] = min(mean_differences)
                result[f"{field}_max_of_paired_seed_means"] = max(mean_differences)
                result[f"{field}_n_realizations_positive_mean"] = sum(
                    v > 0 for v in mean_differences
                )
                result[f"{field}_n_positive_seed_pairs"] = sum(
                    v > 0 for v in differences
                )
            ranges.append(result)
    return summary, ranges


def main() -> None:
    conditions = {
        condition_name(sigma, realization): (sigma, realization)
        for sigma in SIGMAS
        for realization in REALIZATIONS
    }
    source_path = NANO_REPLICATES / "protocol.json"
    source_protocol = json.loads(source_path.read_text(encoding="utf-8"))
    datasets = {
        name: Path(source_protocol["datasets"][name]["path"])
        for name in ("clean", *conditions)
    }
    for name, path in datasets.items():
        if file_identity(path) != source_protocol["datasets"][name]:
            raise RuntimeError(f"Dataset changed since the nano evaluation: {path}")
    nano_jobs = build_jobs(datasets, OUTPUT)
    large_jobs = build_jobs(datasets, OUTPUT, runs=LARGE_RUNS, models=LARGE_MODELS)
    model_factory, runtime = validator_runtime()

    with evaluation_lock(OUTPUT):
        previous_records = []
        provenance = []
        pending = []
        for job in nano_jobs + large_jobs:
            realization = (
                0 if job.condition == "clean" else conditions[job.condition][1]
            )
            if job.model in LARGE_MODELS:
                if realization:
                    pending.append(job)
                    continue
                source = SCALE_OUTPUT
            elif realization:
                source = NANO_REPLICATES
            elif job.condition == "clean":
                source = TABLE_I_OUTPUT
            else:
                source = SEVERITY_OUTPUT
            record = read_record(job, runtime, source)
            if record is None:
                raise RuntimeError(
                    f"Missing same-protocol result for {job.tag} in {source}."
                )
            previous_records.append(record)
            provenance.append(file_identity(source / "records" / job.record_path.name))

        print(
            f"Using the nano image sets and {len(previous_records)} archived results. "
            f"Running {len(pending)} large-model evaluations.",
            flush=True,
        )
        run_jobs(pending, model_factory, runtime)
        records = [read_record(job, runtime) for job in pending]
        if any(record is None for record in records):
            raise RuntimeError(
                "The large-model realization evaluation matrix is incomplete."
            )

        index = export_metrics(previous_records + records, OUTPUT)
        summary, ranges = summarize(index, conditions)
        write_csv(OUTPUT / "realization_pair_summary.csv", summary)
        write_csv(OUTPUT / "realization_pair_ranges.csv", ranges)
        with atomic_text(OUTPUT / "protocol.json") as file:
            json.dump(
                {
                    "runtime": runtime,
                    "validator": VAL_ARGS,
                    "seeds": SEEDS,
                    "sigmas": SIGMAS,
                    "realizations": REALIZATIONS,
                    "nano_dataset_protocol": file_identity(source_path),
                    "datasets": {
                        name: file_identity(path) for name, path in datasets.items()
                    },
                    "reused_records": provenance,
                    "new_large_jobs": [job.tag for job in pending],
                },
                file,
                indent=2,
                allow_nan=False,
            )
        print(
            f"Saved {len(summary)} realization comparisons under {OUTPUT}.", flush=True
        )


if __name__ == "__main__":
    main()
