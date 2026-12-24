"""Validate the nano noise findings on two additional realizations of each graded level."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import cv2
import numpy as np
import yaml

from evaluate_baseline import (
    CLASSES,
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
from evaluate_severity import OUTPUT as SEVERITY_OUTPUT, RETENTION_CUTOFF
from prepare_graded_noise import noise_jpeg
from prepare_severity import dataset_yamls, source_paths
from prepare_robustness import IMAGE_SUFFIXES
from train_nano import DATASET, EXPERIMENT, SEEDS


OUTPUT = EXPERIMENT / "benchmark" / "eval_noise_replicates"
SIGMAS = (5, 10, 20)
REALIZATIONS = (0, 1, 2)


def condition_name(sigma: int, realization: int) -> str:
    graded = f"noise_s{sigma:02d}"
    return f"{graded}_r{realization}" if realization else graded


def check_or_write(path: Path, content: bytes, published: bool) -> None:
    if published:
        if not path.is_file() or path.read_bytes() != content:
            raise RuntimeError(
                f"Published dataset file differs from the verified recipe: {path}"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


def prepare_sets(archived: dict[str, Path]) -> dict[str, Path]:
    paths = source_paths()
    image_names = {relative.with_suffix(".jpg") for relative in paths}
    label_names = {relative.with_suffix(".txt") for relative in paths}
    if len(image_names) != len(paths) or len(label_names) != len(paths):
        raise RuntimeError(
            "Expected one JPEG and one annotation name per validation image."
        )

    existing = {}
    generated = {}
    for sigma in SIGMAS:
        path = archived[condition_name(sigma, 0)]
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        root = Path(data["path"])
        images = root / data["val"]
        labels = root / "labels" / images.relative_to(root / "images")
        existing[sigma] = images, labels
        for realization in REALIZATIONS[1:]:
            condition = condition_name(sigma, realization)
            generated[sigma, realization] = OUTPUT / "sets" / condition / "dataset.yaml"

    published = {key for key, yaml_path in generated.items() if yaml_path.is_file()}
    for i, (relative, source) in enumerate(paths.items(), start=1):
        image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not decode official validation image: {source}")
        image_name = relative.with_suffix(".jpg")
        label_name = relative.with_suffix(".txt")
        label = (DATASET / "labels" / "val" / label_name).read_bytes()
        for sigma, (archive_images, archive_labels) in existing.items():
            original = noise_jpeg(image, sigma, 0, relative.name)
            if (archive_images / image_name).read_bytes() != original:
                raise RuntimeError(
                    f"Archived graded-noise JPEG does not match the recipe: {archive_images / image_name}"
                )
            if (archive_labels / label_name).read_bytes() != label:
                raise RuntimeError(
                    f"Archived graded-noise label differs: {archive_labels / label_name}"
                )
            variants = {original}
            for realization in REALIZATIONS[1:]:
                key = sigma, realization
                root = generated[key].parent
                encoded = noise_jpeg(image, sigma, realization, relative.name)
                if encoded in variants:
                    raise RuntimeError(
                        f"Duplicate JPEG for {relative}, sigma={sigma}, realization={realization}."
                    )
                variants.add(encoded)
                check_or_write(root / "images" / image_name, encoded, key in published)
                check_or_write(root / "labels" / label_name, label, key in published)
        if i % 500 == 0 or i == len(paths):
            print(
                f"Verified noise images and paired labels for {i}/{len(paths)} samples.",
                flush=True,
            )

    datasets = {}
    for (sigma, realization), yaml_path in generated.items():
        root = yaml_path.parent
        images = {
            p.relative_to(root / "images")
            for p in (root / "images").rglob("*")
            if p.suffix.lower() in IMAGE_SUFFIXES
        }
        labels = {
            p.relative_to(root / "labels") for p in (root / "labels").rglob("*.txt")
        }
        if images != image_names or labels != label_names:
            raise RuntimeError(
                f"Image or label inventory differs from the official validation split in {root}."
            )
        data = {
            "train": (DATASET / "images" / "train").as_posix(),
            "val": (root / "images").as_posix(),
            "names": list(CLASSES),
        }
        if yaml_path.is_file():
            if yaml.safe_load(yaml_path.read_text(encoding="utf-8")) != data:
                raise RuntimeError(f"Unexpected dataset configuration in {yaml_path}.")
        else:
            with atomic_text(yaml_path) as file:
                yaml.safe_dump(data, file, sort_keys=False)
        datasets[condition_name(sigma, realization)] = yaml_path
    return datasets


def summarize(index: dict) -> tuple[list[dict], list[dict], list[dict]]:
    by_realization = []
    thresholds = []
    ranges = []
    for model in MODELS:
        model_rows = []
        for realization in REALIZATIONS:
            points = []
            for sigma in SIGMAS:
                condition = condition_name(sigma, realization)
                values = [index[model, seed, condition] for seed in SEEDS]
                maps = [row["map50_95"] for row in values]
                retentions = [row["retention_percent"] for row in values]
                points.append(
                    {
                        "model": model,
                        "realization": realization,
                        "sigma": sigma,
                        "condition": condition,
                        "n_training_seeds": len(SEEDS),
                        "map50_95_mean": mean(maps),
                        "map50_95_sd": stdev(maps),
                        "retention_percent_mean": mean(retentions),
                        "retention_percent_sd": stdev(retentions),
                    }
                )
            model_rows.extend(points)
            previous_sigma = 0
            first_below = ""
            for point in points:
                if point["retention_percent_mean"] < RETENTION_CUTOFF:
                    first_below = point["sigma"]
                    break
                previous_sigma = point["sigma"]
            drops = [
                index[model, seed, condition_name(5, realization)]["map50_95"]
                - index[model, seed, condition_name(10, realization)]["map50_95"]
                for seed in SEEDS
            ]
            thresholds.append(
                {
                    "model": model,
                    "realization": realization,
                    "retention_cutoff_percent": RETENTION_CUTOFF,
                    "previous_sigma": previous_sigma if first_below != "" else "",
                    "first_sigma_below_cutoff": first_below,
                    "map50_95_drop_5_to_10_mean": mean(drops),
                    "map50_95_drop_5_to_10_sd": stdev(drops),
                }
            )
        by_realization.extend(model_rows)
        for sigma in SIGMAS:
            points = [row for row in model_rows if row["sigma"] == sigma]
            row = {"model": model, "sigma": sigma, "n_realizations": len(points)}
            for field in ("map50_95", "retention_percent"):
                means = [point[f"{field}_mean"] for point in points]
                row[f"{field}_min_of_seed_means"] = min(means)
                row[f"{field}_max_of_seed_means"] = max(means)
            ranges.append(row)
    return by_realization, thresholds, ranges


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Verify and prepare the image sets without inference.",
    )
    args = parser.parse_args()
    graded = dataset_yamls()
    archived = {
        "clean": graded["clean"],
        **{condition_name(s, 0): graded[condition_name(s, 0)] for s in SIGMAS},
    }
    archived_jobs = build_jobs(archived, OUTPUT)
    model_factory, runtime = validator_runtime()

    with evaluation_lock(OUTPUT):
        previous_records = []
        provenance = []
        for job in archived_jobs:
            source = TABLE_I_OUTPUT if job.condition == "clean" else SEVERITY_OUTPUT
            previous = read_record(job, runtime, source)
            if previous is None:
                raise RuntimeError(
                    f"Expected same-protocol archived record for {job.tag} under {source}."
                )
            previous_records.append(previous)
            provenance.append(file_identity(source / "records" / job.record_path.name))

        new_datasets = prepare_sets(archived)
        jobs = build_jobs(new_datasets, OUTPUT)
        with atomic_text(OUTPUT / "protocol.json") as file:
            json.dump(
                {
                    "runtime": {
                        **runtime,
                        "opencv": cv2.__version__,
                        "numpy": np.__version__,
                    },
                    "validator": VAL_ARGS,
                    "seeds": SEEDS,
                    "sigmas": SIGMAS,
                    "realizations": REALIZATIONS,
                    "image_count_per_condition": 2051,
                    "annotation_count_per_condition": 4092,
                    "noise_source": str(DATASET / "images" / "val"),
                    "noise_pipeline": "BGR decode, add i.i.d. Gaussian noise in float32, round, clip, JPEG quality 95",
                    "original_seed": "NumPy default_rng; first 32 SHA-256 bits of gauss|sigma|filename",
                    "new_seed": "NumPy default_rng; first 128 SHA-256 bits of gauss|sigma|filename|realization=N",
                    "retention_cutoff_percent": RETENTION_CUTOFF,
                    "datasets": {
                        name: file_identity(path)
                        for name, path in (archived | new_datasets).items()
                    },
                    "reused_records": provenance,
                },
                file,
                indent=2,
                allow_nan=False,
            )
        print(
            f"Ready: {len(new_datasets)} new datasets, {len(jobs)} evaluation jobs, {len(previous_records)} reused records.",
            flush=True,
        )
        if args.prepare_only:
            return

        run_jobs(jobs, model_factory, runtime)
        records = [read_record(job, runtime) for job in jobs]
        if any(record is None for record in records):
            raise RuntimeError("The new-realization evaluation matrix is incomplete.")
        index = export_metrics(previous_records + records, OUTPUT)
        per_realization, thresholds, ranges = summarize(index)
        write_csv(OUTPUT / "realization_summary.csv", per_realization)
        write_csv(OUTPUT / "thresholds_by_realization.csv", thresholds)
        write_csv(OUTPUT / "realization_ranges.csv", ranges)
        print(f"Saved the noise-realization comparisons under {OUTPUT}.", flush=True)


if __name__ == "__main__":
    main()
