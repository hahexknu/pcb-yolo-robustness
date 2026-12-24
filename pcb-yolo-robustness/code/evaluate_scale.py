"""Compare nano and large checkpoints on matched noise and timing protocols."""

from __future__ import annotations

import json
from statistics import mean, stdev

from benchmark_efficiency import (
    MATCHED_OUTPUT,
    VALIDATION_TENSOR_SIZE,
    profile_complexity,
    validation_predictor,
)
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
from evaluate_denoise import BASE_SETS, latency_rows, read_image
from evaluate_severity import OUTPUT as SEVERITY_OUTPUT
from prepare_severity import dataset_yamls
from train_nano import EXPERIMENT, SEEDS


OUTPUT = EXPERIMENT / "benchmark" / "eval_scale"
LARGE_RUNS = EXPERIMENT / "benchmark" / "runs_l"
LARGE_MODELS = {f"{model[:-1]}l": f"{stem[:-1]}l" for model, stem in MODELS.items()}
MODEL_PAIRS = tuple(zip(MODELS, LARGE_MODELS, strict=True))
ACCURACY_FIELDS = ("map50_95", "retention_percent")
TIMING_FIELDS = (
    "inference_params_m",
    "inference_gflops",
    "wall_mean_ms",
    "wall_p95_ms",
    "fps",
)


def pair_summary(by_seed, fields, strata):
    """Summarize both scales and the seed-matched large-minus-nano differences."""
    rows = []
    for nano, large in MODEL_PAIRS:
        for stratum in strata:
            pairs = [
                (by_seed[nano, seed, *stratum], by_seed[large, seed, *stratum])
                for seed in SEEDS
            ]
            row = {"family": nano[:-1], "n_seeds": len(SEEDS)}
            if stratum:
                (row["condition"],) = stratum
            for field in fields:
                nano_values = [nano_row[field] for nano_row, _ in pairs]
                large_values = [large_row[field] for _, large_row in pairs]
                differences = [
                    large_value - nano_value
                    for nano_value, large_value in zip(
                        nano_values, large_values, strict=True
                    )
                ]
                for label, values in (
                    ("nano", nano_values),
                    ("large", large_values),
                    ("delta_l_minus_n", differences),
                ):
                    row[f"{field}_{label}_mean"] = mean(values)
                    row[f"{field}_{label}_sd"] = stdev(values)
            rows.append(row)
    return rows


def main():
    severity = dataset_yamls()
    datasets = {k: severity[k] for k in ("clean", "noise_s05", "noise_s10")}
    datasets["noise"] = BASE_SETS / "noise" / "dataset.yaml"
    nano_jobs = build_jobs(datasets, OUTPUT)
    large_jobs = build_jobs(datasets, OUTPUT, runs=LARGE_RUNS, models=LARGE_MODELS)
    model_factory, runtime = validator_runtime()

    with evaluation_lock(OUTPUT):
        nano_sources = []
        nano_records = []
        for job in nano_jobs:
            source = (
                TABLE_I_OUTPUT
                if job.condition in {"clean", "noise"}
                else SEVERITY_OUTPUT
            )
            record = read_record(job, runtime, source)
            if record is None:
                raise RuntimeError(
                    f"Expected an existing same-protocol nano result for {job.tag} in {source}."
                )
            nano_sources.append(
                file_identity(source / "records" / job.record_path.name)
            )
            nano_records.append(record)

        run_jobs(large_jobs, model_factory, runtime)
        large_records = [read_record(job, runtime) for job in large_jobs]
        if any(record is None for record in large_records):
            raise RuntimeError("The large-model accuracy matrix is incomplete.")
        index = export_metrics(nano_records + large_records, OUTPUT)
        accuracy = pair_summary(index, ACCURACY_FIELDS, [(name,) for name in datasets])
        write_csv(OUTPUT / "accuracy_summary.csv", accuracy)
        print(f"Saved {len(accuracy)} matched n-l accuracy comparisons.", flush=True)

        timing_jobs = [
            job
            for nano_job, large_job in zip(nano_jobs, large_jobs, strict=True)
            if nano_job.condition == "clean"
            for job in (nano_job, large_job)
        ]
        protocol_path = MATCHED_OUTPUT / "benchmark_protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        if (
            protocol["imgsz"] != VALIDATION_TENSOR_SIZE
            or not protocol["matches_validation_preprocessing"]
        ):
            raise RuntimeError(
                f"Expected the matched 352 px timing protocol in {protocol_path}."
            )
        sample = protocol["image_sample"]
        images = [read_image(BASE_SETS / "clean" / "images" / path) for path in sample]
        complexity = [
            profile_complexity(job, model_factory, tensor_size=VALIDATION_TENSOR_SIZE)
            for job in timing_jobs
        ]
        latencies = latency_rows(
            timing_jobs,
            model_factory,
            images,
            input_name="clean",
            tensor_size=VALIDATION_TENSOR_SIZE,
            predictor=validation_predictor(),
        )
        timing = {
            (row["model"], row["seed"]): row
            for row in latencies
            if row["filter"] == "none"
        }
        by_seed = [row | timing[row["model"], row["seed"]] for row in complexity]
        timing_index = {(row["model"], row["seed"]): row for row in by_seed}
        write_csv(OUTPUT / "complexity.csv", complexity)
        write_csv(OUTPUT / "latency.csv", latencies)
        write_csv(OUTPUT / "efficiency_by_seed.csv", by_seed)
        write_csv(
            OUTPUT / "efficiency_summary.csv",
            pair_summary(timing_index, TIMING_FIELDS, [()]),
        )
        timing_protocol = {
            key: value for key, value in protocol.items() if key != "accuracy_sources"
        }
        timing_protocol.update(
            inputs=["clean"], runtime={**protocol["runtime"], **runtime}
        )
        with atomic_text(OUTPUT / "protocol.json") as file:
            json.dump(
                {
                    "runtime": runtime,
                    "conditions": {
                        name: file_identity(path) for name, path in datasets.items()
                    },
                    "validator": VAL_ARGS,
                    "seeds": SEEDS,
                    "nano_sources": nano_sources,
                    "timing_protocol_source": file_identity(protocol_path),
                    "timing": timing_protocol,
                    "timing_summary_filter": "none",
                },
                file,
                indent=2,
            )
        print(
            f"Saved the matched accuracy and efficiency results in {OUTPUT}.",
            flush=True,
        )


if __name__ == "__main__":
    main()
