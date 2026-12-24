"""Run a fresh three-model, three-seed paired Gaussian denoising evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter_ns

import cv2
import numpy as np
import yaml

from evaluate_baseline import (
    CLASSES,
    MODELS,
    VAL_ARGS,
    Evaluation,
    atomic_text,
    build_jobs,
    evaluation_lock,
    export_metrics,
    read_record,
    run_jobs,
    validator_runtime,
    write_csv,
)
from prepare_severity import source_paths
from train_nano import DATASET, DEVICE, EXPERIMENT, IMAGE_SIZE, SEEDS


OUTPUT = EXPERIMENT / "benchmark" / "eval_denoise_fresh"
BASE_SETS = EXPERIMENT / "robust_sets"
INPUT_CONDITIONS = ("clean", "noise")
FILTER_SUFFIX = "_gaussian3"
LATENCY_IMAGES = 200
WARMUP_IMAGES = 20
PREDICT_CONF = 0.25


def read_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"OpenCV could not read {path}.")
    return image


def gaussian3(image: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(image, (3, 3), sigmaX=0, borderType=cv2.BORDER_DEFAULT)


def prepare_inputs() -> tuple[dict[str, Path], list[Path]]:
    originals = source_paths()
    expected_labels = {
        relative.with_suffix(".txt"): (DATASET / "labels" / "val" / relative.with_suffix(".txt")).read_bytes()
        for relative in originals
    }
    datasets = {}
    for condition in INPUT_CONDITIONS:
        source = BASE_SETS / condition
        baseline_yaml = source / "dataset.yaml"
        config = yaml.safe_load(baseline_yaml.read_text(encoding="utf-8"))
        if Path(config["val"]) != source / "images" or tuple(config["names"]) != CLASSES:
            raise RuntimeError(f"Unexpected validation path or labels in {baseline_yaml}.")
        datasets[condition] = baseline_yaml
        filtered_name = f"{condition}{FILTER_SUFFIX}"
        target = OUTPUT / "filtered_sets" / filtered_name
        filtered_yaml = target / "dataset.yaml"
        generate = not filtered_yaml.is_file()

        for relative in originals:
            label = relative.with_suffix(".txt")
            if (source / "labels" / label).read_bytes() != expected_labels[label]:
                raise RuntimeError(f"Label differs from the official annotation: {source / 'labels' / label}.")
            filtered = gaussian3(read_image(source / "images" / relative))
            destination = target / "images" / relative.with_suffix(".png")
            target_label = target / "labels" / label
            if generate:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(destination), filtered, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
                    raise OSError(f"Could not write {destination}.")
                target_label.parent.mkdir(parents=True, exist_ok=True)
                target_label.write_bytes(expected_labels[label])
            if not np.array_equal(read_image(destination), filtered) or target_label.read_bytes() != expected_labels[label]:
                raise RuntimeError(f"Filtered pixels or labels changed unexpectedly: {destination}.")

        expected_pngs = {path.with_suffix(".png") for path in originals}
        saved_pngs = {path.relative_to(target / "images") for path in (target / "images").rglob("*.png")}
        if saved_pngs != expected_pngs:
            raise RuntimeError(f"Filtered image inventory differs from the original split: {target}.")
        if generate:
            with atomic_text(filtered_yaml) as file:
                yaml.safe_dump({
                    "train": (DATASET / "images" / "train").as_posix(),
                    "val": (target / "images").as_posix(),
                    "names": list(CLASSES),
                }, file, sort_keys=False)
        datasets[filtered_name] = filtered_yaml
        print(f"Verified {condition} and {filtered_name}: {len(originals)} paired images and identical labels.", flush=True)

    noise_images = [BASE_SETS / "noise" / "images" / relative for relative in originals]
    return datasets, noise_images


def latency_rows(
    jobs: list[Evaluation],
    model_factory,
    images: list[np.ndarray],
    *,
    input_name: str = "noise",
    tensor_size: int = IMAGE_SIZE,
    predictor=None,
) -> list[dict]:
    import torch

    predict_args = {
        "imgsz": tensor_size, "device": DEVICE, "half": VAL_ARGS["half"], "batch": 1,
        "conf": PREDICT_CONF, "iou": VAL_ARGS["iou"], "max_det": VAL_ARGS["max_det"], "verbose": False,
    }
    if predictor is not None:
        predict_args["predictor"] = predictor
    stages = ("preprocess", "inference", "postprocess")
    rows = []
    for job in jobs:
        model = model_factory(str(job.weight))
        for image in images[:WARMUP_IMAGES]:
            model.predict(image, **predict_args)
            model.predict(gaussian3(image), **predict_args)

        times = {False: [], True: []}
        stage_times = {filtered: {stage: [] for stage in stages} for filtered in times}
        filter_times = []
        for i, image in enumerate(images):
            # Alternate the order while timing both variants on exactly the same decoded frame.
            for filtered in ((False, True) if i % 2 == 0 else (True, False)):
                torch.cuda.synchronize(DEVICE)
                start = perf_counter_ns()
                frame = gaussian3(image) if filtered else image
                filter_end = perf_counter_ns() if filtered else start
                result = model.predict(frame, **predict_args)[0]
                torch.cuda.synchronize(DEVICE)
                times[filtered].append((perf_counter_ns() - start) / 1e6)
                if filtered:
                    filter_times.append((filter_end - start) / 1e6)
                for stage in stages:
                    stage_times[filtered][stage].append(result.speed[stage])

        for filtered, values in times.items():
            wall_mean = mean(values)
            rows.append({
                "model": job.model,
                "seed": job.seed,
                "input": input_name,
                "filter": "gaussian3" if filtered else "none",
                "batch": 1,
                "imgsz": tensor_size,
                "frames": len(images),
                "warmup_frames": min(WARMUP_IMAGES, len(images)),
                "confidence": PREDICT_CONF,
                "filter_cpu_mean_ms": mean(filter_times) if filtered else 0.0,
                "wall_mean_ms": wall_mean,
                "wall_median_ms": float(np.median(values)),
                "wall_p95_ms": float(np.percentile(values, 95)),
                "fps": 1000 / wall_mean,
                **{f"{stage}_mean_ms": mean(stage_times[filtered][stage]) for stage in stages},
            })
        print(f"Measured {input_name} latency for {job.model} seed {job.seed}.", flush=True)
    return rows


def paired_results(index: dict, records: list[dict], latencies: list[dict]) -> tuple[list[dict], list[dict]]:
    timing = {(row["model"], row["seed"], row["filter"]): row for row in latencies}
    cfo = {
        (row["model"], row["seed"], row["condition"]): row["background_fp"]
        for record in records for row in record["per_class"] if row["class"] == "CFO"
    }
    per_seed = []
    summary = []
    for model in MODELS:
        model_rows = []
        for seed in SEEDS:
            clean = index[model, seed, "clean"]["map50_95"]
            noise = index[model, seed, "noise"]["map50_95"]
            clean_filtered = index[model, seed, "clean_gaussian3"]["map50_95"]
            noise_filtered = index[model, seed, "noise_gaussian3"]["map50_95"]
            if clean <= noise:
                raise RuntimeError(f"Expected a positive Clean-to-noise mAP loss for {model} seed {seed}.")
            unfiltered_time = timing[model, seed, "none"]
            filtered_time = timing[model, seed, "gaussian3"]
            model_rows.append({
                "model": model,
                "seed": seed,
                "clean_map50_95": clean,
                "clean_gaussian3_map50_95": clean_filtered,
                "clean_map_change": clean_filtered - clean,
                "noise_map50_95": noise,
                "noise_gaussian3_map50_95": noise_filtered,
                "noise_map_gain": noise_filtered - noise,
                "recovered_loss_percent": 100 * (noise_filtered - noise) / (clean - noise),
                "noise_background_cfo_fp": cfo[model, seed, "noise"],
                "noise_gaussian3_background_cfo_fp": cfo[model, seed, "noise_gaussian3"],
                "no_filter_wall_mean_ms": unfiltered_time["wall_mean_ms"],
                "gaussian3_wall_mean_ms": filtered_time["wall_mean_ms"],
                "wall_mean_change_ms": filtered_time["wall_mean_ms"] - unfiltered_time["wall_mean_ms"],
                "gaussian3_cpu_mean_ms": filtered_time["filter_cpu_mean_ms"],
            })
        fields = [field for field in model_rows[0] if field not in {"model", "seed"}]
        row = {"model": model, "n_seeds": len(SEEDS)}
        for field in fields:
            values = [result[field] for result in model_rows]
            row[f"{field}_mean"] = mean(values)
            row[f"{field}_sd"] = stdev(values)
        summary.append(row)
        per_seed.extend(model_rows)
    return per_seed, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true", help="Generate and validate filtered images only.")
    mode.add_argument("--smoke-test", action="store_true", help="Evaluate just YOLOv8n seed 0 on filtered noise.")
    args = parser.parse_args()

    with evaluation_lock(OUTPUT):
        datasets, noise_paths = prepare_inputs()
        jobs = build_jobs(datasets, OUTPUT)
        if args.prepare_only:
            print(f"Ready for {len(jobs)} fresh paired evaluations under {OUTPUT}.", flush=True)
            return

        model_factory, runtime = validator_runtime()
        selected = jobs
        if args.smoke_test:
            selected = [next(job for job in jobs if job.tag == "YOLOv8n_s0_noise_gaussian3")]
        run_jobs(selected, model_factory, runtime)
        records = [record for job in jobs if (record := read_record(job, runtime)) is not None]
        index = export_metrics(records, OUTPUT)

        if not args.smoke_test and len(records) == len(jobs):
            sample = np.linspace(0, len(noise_paths) - 1, LATENCY_IMAGES, dtype=int)
            images = [read_image(noise_paths[i]) for i in sample]
            latencies = latency_rows([job for job in jobs if job.condition == "noise"], model_factory, images)
            seeds, summary = paired_results(index, records, latencies)
            write_csv(OUTPUT / "latency.csv", latencies)
            write_csv(OUTPUT / "denoise_by_seed.csv", seeds)
            write_csv(OUTPUT / "denoise_summary.csv", summary)

        print(f"Saved {len(records)}/{len(jobs)} fresh denoising evaluations under {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
