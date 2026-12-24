"""Measure batch-1 efficiency and join it with the paired accuracy results."""

from __future__ import annotations

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean, stdev

import cv2
import numpy as np

from evaluate_baseline import (
    CONDITIONS,
    MODELS,
    OUTPUT as TABLE_I_OUTPUT,
    VAL_ARGS,
    Evaluation,
    atomic_text,
    build_jobs,
    evaluation_lock,
    file_identity,
    validator_runtime,
    write_csv,
)
from evaluate_denoise import (
    BASE_SETS,
    LATENCY_IMAGES,
    OUTPUT as DENOISE_OUTPUT,
    PREDICT_CONF,
    WARMUP_IMAGES,
    latency_rows,
    read_image,
)
from prepare_severity import source_paths
from train_nano import DEVICE, EXPERIMENT, IMAGE_SIZE, SEEDS


OUTPUT = EXPERIMENT / "benchmark" / "efficiency"
MATCHED_OUTPUT = EXPERIMENT / "benchmark" / "efficiency_matched_352"
VALIDATION_BORDER = 16
VALIDATION_TENSOR_SIZE = IMAGE_SIZE + 2 * VALIDATION_BORDER
VALIDATION_BORDER_VALUE = 114
INPUTS = ("clean", "noise")
FILTERS = ("none", "gaussian3")
TIME_FIELDS = ("wall_mean_ms", "wall_median_ms", "wall_p95_ms", "fps")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def accuracy_inputs() -> dict:
    table_i_path = TABLE_I_OUTPUT / "metrics.csv"
    denoise_path = DENOISE_OUTPUT / "denoise_by_seed.csv"
    baseline_rows = read_csv(table_i_path)
    baseline = {
        (row["model"], int(row["seed"]), row["condition"]): row for row in baseline_rows
    }
    denoise_rows = read_csv(denoise_path)
    denoise = {(row["model"], int(row["seed"])): row for row in denoise_rows}
    expected = {(model, seed) for model in MODELS for seed in SEEDS}
    if len(denoise_rows) != len(denoise) or denoise.keys() != expected:
        raise ValueError(
            f"Expected one fresh denoising result per model and seed in {denoise_path}."
        )
    if len(baseline_rows) != len(baseline) or baseline.keys() != {
        (model, seed, condition) for model, seed in expected for condition in CONDITIONS
    }:
        raise ValueError(
            f"Expected the full Table I evaluation matrix in {table_i_path}."
        )

    accuracy = {}
    for model in MODELS:
        for seed in SEEDS:
            clean = float(baseline[model, seed, "clean"]["map50_95"])
            noise = float(baseline[model, seed, "noise"]["map50_95"])
            filtered = denoise[model, seed]
            if not isclose(clean, float(filtered["clean_map50_95"])) or not isclose(
                noise, float(filtered["noise_map50_95"])
            ):
                raise ValueError(
                    f"Clean or noise baselines differ between these two stages for {model} seed {seed}."
                )
            accuracy[model, seed, "none"] = {
                "clean_map50_95": clean,
                "noise_map50_95": noise,
                "noise_retention_percent": 100 * noise / clean,
                "mean_retention_percent": mean(
                    float(baseline[model, seed, condition]["retention_percent"])
                    for condition in CONDITIONS[1:]
                ),
                "noise_loss_recovered_percent": "",
            }
            clean_filtered = float(filtered["clean_gaussian3_map50_95"])
            noise_filtered = float(filtered["noise_gaussian3_map50_95"])
            accuracy[model, seed, "gaussian3"] = {
                "clean_map50_95": clean_filtered,
                "noise_map50_95": noise_filtered,
                "noise_retention_percent": 100 * noise_filtered / clean_filtered,
                "mean_retention_percent": "",
                "noise_loss_recovered_percent": float(
                    filtered["recovered_loss_percent"]
                ),
            }
    return accuracy


def validation_predictor():
    from ultralytics.engine.results import Results
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils.ops import scale_boxes

    class MatchedValidationPredictor(DetectionPredictor):
        def pre_transform(self, images):
            frames = []
            for image in images:
                height, width = image.shape[:2]
                if height != width:
                    raise ValueError(
                        "This matched protocol expects square DsPCBSD+ crops."
                    )
                resized = cv2.resize(
                    image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR
                )
                frames.append(
                    cv2.copyMakeBorder(
                        resized,
                        VALIDATION_BORDER,
                        VALIDATION_BORDER,
                        VALIDATION_BORDER,
                        VALIDATION_BORDER,
                        cv2.BORDER_CONSTANT,
                        value=(VALIDATION_BORDER_VALUE,) * 3,
                    )
                )
            return frames

        def construct_result(self, pred, img, orig_img, img_path):
            gain = IMAGE_SIZE / orig_img.shape[0]
            ratio_pad = ((gain, gain), (VALIDATION_BORDER, VALIDATION_BORDER))
            pred[:, :4] = scale_boxes(
                img.shape[2:], pred[:, :4], orig_img.shape, ratio_pad=ratio_pad
            )
            return Results(
                orig_img, path=img_path, names=self.model.names, boxes=pred[:, :6]
            )

    return MatchedValidationPredictor


def profile_complexity(
    job: Evaluation, model_factory, *, tensor_size: int = IMAGE_SIZE
) -> dict:
    import thop
    import torch

    network = model_factory(str(job.weight)).model
    checkpoint_params = sum(p.numel() for p in network.parameters())
    device = torch.device(f"cuda:{DEVICE}")
    network = network.to(device).float().eval().fuse(verbose=False)
    deploy_params = sum(p.numel() for p in network.parameters())
    tensor = torch.zeros((1, 3, tensor_size, tensor_size), device=device)
    with torch.no_grad():
        macs = thop.profile(network, inputs=(tensor,), verbose=False)[0]
    if checkpoint_params <= 0 or deploy_params <= 0 or macs <= 0:
        raise RuntimeError(f"Could not profile {job.model} seed {job.seed}.")

    return {
        "model": job.model,
        "seed": job.seed,
        "checkpoint_params": checkpoint_params,
        "inference_params": deploy_params,
        "inference_params_m": deploy_params / 1e6,
        "inference_gflops": float(2 * macs / 1e9),
        "imgsz": tensor_size,
        "postprocessing": "end-to-end" if getattr(network, "end2end", False) else "NMS",
        "weights": str(job.weight),
    }


def combine_results(
    complexity: list[dict], latencies: list[dict], accuracy: dict
) -> tuple[list[dict], list[dict]]:
    timing = {(r["model"], r["seed"], r["input"], r["filter"]): r for r in latencies}
    per_seed = []
    for profile in complexity:
        model, seed = profile["model"], profile["seed"]
        for filter_name in FILTERS:
            per_seed.append(
                {
                    "model": model,
                    "seed": seed,
                    "filter": filter_name,
                    "checkpoint_params_m": profile["checkpoint_params"] / 1e6,
                    "inference_params_m": profile["inference_params_m"],
                    "inference_gflops": profile["inference_gflops"],
                    "postprocessing": profile["postprocessing"],
                    **{
                        f"{input_name}_{field}": timing[
                            model, seed, input_name, filter_name
                        ][field]
                        for input_name in INPUTS
                        for field in TIME_FIELDS
                    },
                    **accuracy[model, seed, filter_name],
                }
            )

    summary = []
    for model in MODELS:
        for filter_name in FILTERS:
            group = [
                r
                for r in per_seed
                if r["model"] == model and r["filter"] == filter_name
            ]
            if {r["seed"] for r in group} != set(SEEDS) or len(group) != len(SEEDS):
                raise RuntimeError(
                    f"Expected all three seeds for {model} with filter {filter_name}."
                )
            row = {
                "model": model,
                "filter": filter_name,
                "n_seeds": len(group),
                "postprocessing": group[0]["postprocessing"],
            }
            for field in group[0]:
                if field in {"model", "seed", "filter", "postprocessing"}:
                    continue
                values = [r[field] for r in group if r[field] != ""]
                row[f"{field}_mean"] = mean(values) if values else ""
                row[f"{field}_sd"] = stdev(values) if len(values) > 1 else ""
            summary.append(row)
    return per_seed, summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--match-validation",
        action="store_true",
        help="Time 320 px content padded to the 352 px validation tensor.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Check all three seed-0 models on eight frames, without publishing timings.",
    )
    args = parser.parse_args()
    output = MATCHED_OUTPUT if args.match_validation else OUTPUT
    tensor_size = VALIDATION_TENSOR_SIZE if args.match_validation else IMAGE_SIZE
    accuracy = accuracy_inputs()
    jobs = build_jobs({"clean": BASE_SETS / "clean" / "dataset.yaml"}, output)
    selected = [job for job in jobs if job.seed == 0] if args.smoke_test else jobs
    originals = list(source_paths())
    frames = 8 if args.smoke_test else LATENCY_IMAGES
    sample = [
        originals[i] for i in np.linspace(0, len(originals) - 1, frames, dtype=int)
    ]
    model_factory, runtime = validator_runtime()
    predictor = validation_predictor() if args.match_validation else None
    print(
        f"Batch-1 benchmark on {tensor_size} × {tensor_size} input tensors.", flush=True
    )

    with evaluation_lock(output):
        complexity = [
            profile_complexity(job, model_factory, tensor_size=tensor_size)
            for job in selected
        ]
        latencies = []
        for name in INPUTS:
            images = [read_image(BASE_SETS / name / "images" / path) for path in sample]
            latencies.extend(
                latency_rows(
                    selected,
                    model_factory,
                    images,
                    input_name=name,
                    tensor_size=tensor_size,
                    predictor=predictor,
                )
            )

        if args.smoke_test:
            for row in complexity:
                print(
                    f"{row['model']}: {row['inference_params_m']:.3f} M parameters, {row['inference_gflops']:.3f} GFLOPs."
                )
            print(
                f"Smoke test passed for {len(complexity)} model profiles and {len(latencies)} timing conditions.",
                flush=True,
            )
            return

        per_seed, summary = combine_results(complexity, latencies, accuracy)
        write_csv(output / "complexity.csv", complexity)
        write_csv(output / "latency.csv", latencies)
        write_csv(output / "tradeoff_by_seed.csv", per_seed)
        write_csv(output / "tradeoff_summary.csv", summary)
        with atomic_text(output / "benchmark_protocol.json") as file:
            json.dump(
                {
                    "runtime": {**runtime, "opencv": cv2.__version__},
                    "imgsz": tensor_size,
                    "content_hw": [IMAGE_SIZE, IMAGE_SIZE],
                    "matches_validation_preprocessing": args.match_validation,
                    "border_each_side_px": VALIDATION_BORDER
                    if args.match_validation
                    else 0,
                    "border_value": VALIDATION_BORDER_VALUE
                    if args.match_validation
                    else None,
                    "batch": 1,
                    "precision": "FP32",
                    "warmup_frames_per_condition": WARMUP_IMAGES,
                    "confidence": PREDICT_CONF,
                    "nms_iou": VAL_ARGS["iou"],
                    "max_detections": VAL_ARGS["max_det"],
                    "timing_scope": "Decoded image in RAM to final detections, including online Gaussian filtering when enabled",
                    "complexity_method": f"Fused inference graph; THOP profile on a 1x3x{tensor_size}x{tensor_size} input; GFLOPs = 2 x MACs / 1e9",
                    "inputs": list(INPUTS),
                    "image_sample": [path.as_posix() for path in sample],
                    "accuracy_sources": [
                        file_identity(TABLE_I_OUTPUT / "metrics.csv"),
                        file_identity(DENOISE_OUTPUT / "denoise_by_seed.csv"),
                    ],
                },
                file,
                indent=2,
                allow_nan=False,
            )
        print(f"Saved {len(summary)} trade-off rows under {output}.", flush=True)


if __name__ == "__main__":
    main()
