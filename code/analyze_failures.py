"""Measure size-specific misses and CFO errors, and render the paired example."""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import yaml
from PIL import Image

from evaluate_baseline import (
    CLASSES,
    MODELS,
    VAL_ARGS,
    Evaluation,
    atomic_text,
    build_jobs,
    evaluation_lock,
    file_identity,
    validator_runtime,
    write_csv,
)
from evaluate_denoise import OUTPUT as DENOISE_OUTPUT
from prepare_severity import LEVELS, dataset_yamls
from prepare_robustness import IMAGE_SUFFIXES
from train_nano import DATASET, EXPERIMENT


OUTPUT = EXPERIMENT / "benchmark" / "failure_analysis"
EXAMPLE = "0044633"
EXAMPLE_CONDITIONS = {
    "clean": "Clean",
    "noise": "Gaussian noise (σ = 20)",
    "noise_gaussian3": "After 3 × 3 Gaussian filter",
}
SIZE_GROUPS = ("small", "medium", "large")
CONFIDENCE = 0.25
MATCH_IOU = 0.45
CFO = CLASSES.index("CFO")
CAPTURE_ARGS = {**VAL_ARGS, "plots": False, "save_txt": True}


def read_labels(path: Path) -> np.ndarray:
    lines = [
        line.split()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return np.asarray(lines, dtype=float).reshape(-1, 5)


def split_sizes(split: str) -> dict[str, tuple[np.ndarray, tuple[int, int]]]:
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split
    records = {}
    for path in sorted(image_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        label_path = label_dir / path.relative_to(image_dir).with_suffix(".txt")
        with Image.open(path) as image:
            size = image.size
        if path.stem in records:
            raise RuntimeError(f"Duplicate image stem: {path.stem}.")
        records[path.stem] = read_labels(label_path), size
    return records


def area_cutoffs(training: dict) -> list[float]:
    areas = np.concatenate(
        [
            labels[:, 3] * width * labels[:, 4] * height
            for labels, (width, height) in training.values()
        ]
    )
    if len(training) != 8208 or len(areas) != 16184:
        raise RuntimeError(
            "Expected 8,208 training images with 16,184 annotated boxes."
        )
    return np.quantile(areas, [0.25, 0.75]).tolist()


def box_coordinates(labels: np.ndarray) -> np.ndarray:
    half_size = labels[:, 3:5] / 2
    return np.column_stack((labels[:, 1:3] - half_size, labels[:, 1:3] + half_size))


def box_areas(boxes: np.ndarray) -> np.ndarray:
    return np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)


def overlap(ground_truth: np.ndarray, detections: np.ndarray) -> np.ndarray:
    left = np.maximum(ground_truth[:, None, :2], detections[None, :, :2])
    right = np.minimum(ground_truth[:, None, 2:], detections[None, :, 2:])
    intersection = np.maximum(right - left, 0).prod(axis=2)
    union = (
        box_areas(ground_truth)[:, None] + box_areas(detections)[None, :] - intersection
    )
    return np.divide(
        intersection, union, out=np.zeros_like(intersection), where=union > 0
    )


def match_boxes(iou: np.ndarray, eligible: np.ndarray) -> np.ndarray:
    """Assign each prediction at most one ground truth, visiting eligible pairs in decreasing IoU."""
    matches = np.full(iou.shape[1], -1, dtype=int)
    used_truth = set()
    candidates = np.argwhere(eligible)
    scores = iou[candidates[:, 0], candidates[:, 1]]
    for truth, pred in candidates[np.argsort(-scores, kind="stable")]:
        if matches[pred] == -1 and truth not in used_truth:
            matches[pred] = truth
            used_truth.add(truth)
    return matches


def collect_predictions(job: Evaluation, model_factory, example_only: bool = False):
    from ultralytics.models.yolo.detect.val import DetectionValidator

    predictions = {}

    class CollectValidator(DetectionValidator):
        def save_one_txt(self, predn, save_conf, shape, file):
            keep = predn["conf"] > CONFIDENCE
            classes = predn["cls"][keep].cpu().numpy()
            scores = predn["conf"][keep].cpu().numpy()
            height, width = shape
            boxes = predn["bboxes"][keep].cpu().numpy() / [width, height, width, height]
            predictions[file.stem] = np.column_stack((classes, scores, boxes))

    settings = {**CAPTURE_ARGS, "workers": 0} if example_only else CAPTURE_ARGS
    metrics = model_factory(str(job.weight)).val(
        validator=CollectValidator,
        data=str(job.data),
        project=str(job.output / "validation"),
        name=job.tag,
        exist_ok=True,
        **settings,
    )
    return metrics, predictions


def prediction_errors(labels: np.ndarray, predictions: np.ndarray):
    truth_classes = labels[:, 0].astype(int)
    pred_classes = predictions[:, 0].astype(int)
    iou = overlap(box_coordinates(labels), predictions[:, 2:])
    eligible = iou > MATCH_IOU
    label_matches = match_boxes(
        iou, eligible & (truth_classes[:, None] == pred_classes[None, :])
    )
    detection_matches = match_boxes(iou, eligible)
    unmatched = detection_matches < 0
    wrong_class = np.zeros(len(predictions), dtype=bool)
    wrong_class[~unmatched] = (
        truth_classes[detection_matches[~unmatched]] != pred_classes[~unmatched]
    )
    return label_matches[label_matches >= 0], unmatched, wrong_class


def case_boxes(
    predictions: np.ndarray, unmatched: np.ndarray, wrong_class: np.ndarray
) -> list[dict]:
    return [
        {
            "class": CLASSES[int(row[0])],
            "confidence": float(row[1]),
            "xyxy": row[2:].tolist(),
            "error": "unmatched" if background else "wrong_class" if wrong else "",
        }
        for row, background, wrong in zip(
            predictions, unmatched, wrong_class, strict=True
        )
    ]


def analyze_case(
    job: Evaluation, model_factory, validation: dict, cutoffs: list[float]
) -> dict:
    metrics, predictions = collect_predictions(job, model_factory)
    if int(metrics.nt_per_class.sum()) != 4092 or set(metrics.names.values()) != set(
        CLASSES
    ):
        raise RuntimeError(f"Unexpected number of defects or classes for {job.tag}.")
    if predictions.keys() - validation.keys():
        raise RuntimeError(f"Unexpected image stems for {job.tag}.")

    support = np.zeros((len(CLASSES), len(SIZE_GROUPS)), dtype=int)
    hits = np.zeros_like(support)
    cfo_background = 0
    cfo_wrong_class = 0
    all_background = 0
    cfo_background_areas = []
    example = []
    for stem, (labels, (width, height)) in validation.items():
        detected = predictions.get(stem, np.empty((0, 6)))
        matched, unmatched, wrong_class = prediction_errors(labels, detected)
        true_classes = labels[:, 0].astype(int)
        groups = np.searchsorted(
            cutoffs, labels[:, 3] * width * labels[:, 4] * height, side="left"
        )
        np.add.at(support, (true_classes, groups), 1)
        np.add.at(hits, (true_classes[matched], groups[matched]), 1)

        is_cfo = detected[:, 0] == CFO
        cfo_background += int((is_cfo & unmatched).sum())
        cfo_wrong_class += int((is_cfo & wrong_class).sum())
        all_background += int(unmatched.sum())
        cfo_background_areas.extend(
            box_areas(detected[is_cfo & unmatched, 2:]).tolist()
        )
        if stem == EXAMPLE:
            example = case_boxes(detected, unmatched, wrong_class)

    common = {"model": job.model, "seed": job.seed, "condition": job.condition}
    size_rows = []
    for name, totals, matched in zip(
        (*CLASSES, "ALL"),
        (*support, support.sum(axis=0)),
        (*hits, hits.sum(axis=0)),
        strict=True,
    ):
        for size, count, hit in zip(SIZE_GROUPS, totals, matched, strict=True):
            size_rows.append(
                {
                    **common,
                    "class": name,
                    "size": size,
                    "instances": int(count),
                    "matched": int(hit),
                    "missed": int(count - hit),
                    "recall": float(hit / count) if count else "",
                    "miss_rate": float((count - hit) / count) if count else "",
                }
            )
    ap_rows = []
    for index, class_id in enumerate(metrics.box.ap_class_index):
        _, _, ap50, ap = metrics.box.class_result(index)
        ap_rows.append(
            {
                **common,
                "class": CLASSES[class_id],
                "instances": int(metrics.nt_per_class[class_id]),
                "ap50": float(ap50),
                "ap50_95": float(ap),
            }
        )
    if len(ap_rows) != len(CLASSES) or int(support.sum()) != 4092:
        raise RuntimeError(f"Incomplete class or size accounting for {job.tag}.")

    return {
        "size": size_rows,
        "ap": ap_rows,
        "cfo": {
            **common,
            "images": len(validation),
            "all_unmatched_predictions": all_background,
            "cfo_unmatched": cfo_background,
            "cfo_wrong_class": cfo_wrong_class,
            "cfo_unmatched_per_image": cfo_background / len(validation),
            "cfo_share_of_unmatched": cfo_background / all_background
            if all_background
            else "",
            "cfo_unmatched_area_median_fraction": float(np.median(cfo_background_areas))
            if cfo_background_areas
            else "",
            "cfo_unmatched_area_ge_half": sum(
                area >= 0.5 for area in cfo_background_areas
            ),
        },
        "example": example,
    }


def analysis_datasets() -> dict[str, Path]:
    severity = dataset_yamls()
    return {
        **{condition: severity[condition] for _, condition in LEVELS["noise"]},
        "noise": EXPERIMENT / "robust_sets" / "noise" / "dataset.yaml",
        "noise_gaussian3": DENOISE_OUTPUT
        / "filtered_sets"
        / "noise_gaussian3"
        / "dataset.yaml",
    }


def original_example_images(datasets: dict[str, Path]) -> dict[str, Path]:
    images = {}
    for condition in EXAMPLE_CONDITIONS:
        path = datasets[condition]
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        val_images = Path(config.get("path", path.parent)) / config["val"]
        candidates = [
            p
            for p in val_images.rglob(f"{EXAMPLE}.*")
            if p.suffix.lower() in IMAGE_SUFFIXES
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected one copy of image {EXAMPLE} under {val_images}."
            )
        images[condition] = candidates[0]
    return images


def save_figure(
    image_paths: dict[str, Path], labels: np.ndarray, predictions: dict
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    images = {}
    for name, path in image_paths.items():
        with Image.open(path) as image:
            images[name] = np.asarray(image.convert("RGB"))
    colors = {"truth": "#FFD43B", "cfo_error": "#FF6584", "prediction": "#58CCFF"}
    figure, axes = plt.subplots(
        len(MODELS), len(EXAMPLE_CONDITIONS), figsize=(6.6, 6.1)
    )
    figure.subplots_adjust(
        left=0.10, right=0.98, top=0.92, bottom=0.085, wspace=0.035, hspace=0.07
    )

    for i, model in enumerate(MODELS):
        for j, (condition, title) in enumerate(EXAMPLE_CONDITIONS.items()):
            ax = axes[i, j]
            pixels = images[condition]
            height, width = pixels.shape[:2]
            ax.imshow(pixels)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=9, pad=5)
            if j == 0:
                ax.set_ylabel(model, fontsize=9)
            scale = np.asarray([width, height, width, height])
            for box in box_coordinates(labels) * scale:
                x1, y1, x2, y2 = box
                ax.add_patch(
                    Rectangle(
                        (x1, y1),
                        x2 - x1,
                        y2 - y1,
                        fill=False,
                        edgecolor=colors["truth"],
                        linestyle="--",
                        linewidth=1.5,
                        zorder=4,
                    )
                )
            boxes = predictions[model, condition]
            for rank, detection in enumerate(boxes):
                x1, y1, x2, y2 = np.asarray(detection["xyxy"]) * scale
                cfo_error = detection["class"] == "CFO" and bool(detection["error"])
                color = colors["cfo_error"] if cfo_error else colors["prediction"]
                name = "CFO FP" if cfo_error else detection["class"]
                ax.add_patch(
                    Rectangle(
                        (x1, y1),
                        x2 - x1,
                        y2 - y1,
                        fill=False,
                        edgecolor=color,
                        linestyle=":" if detection["error"] and not cfo_error else "-",
                        linewidth=1.4,
                        zorder=3 if cfo_error else 2,
                    )
                )
                ax.text(
                    0.03,
                    0.96 - 0.085 * rank,
                    f"{name} {detection['confidence']:.2f}",
                    transform=ax.transAxes,
                    verticalalignment="top",
                    fontsize=7,
                    color=color,
                    bbox={"facecolor": "#121212", "edgecolor": "none", "pad": 1.3},
                    zorder=5,
                )
            if not boxes:
                ax.text(
                    0.03,
                    0.96,
                    "No detection above 0.25",
                    transform=ax.transAxes,
                    va="top",
                    fontsize=7,
                    color="white",
                    bbox={"facecolor": "#121212", "edgecolor": "none", "pad": 1.3},
                )

    legend = [
        Line2D(
            [0], [0], color=colors["truth"], linestyle="--", label="SC ground truth"
        ),
        Line2D([0], [0], color=colors["cfo_error"], label="CFO false positive"),
        Line2D([0], [0], color=colors["prediction"], label="Other predictions"),
    ]
    figure.legend(
        handles=legend,
        ncol=3,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        fontsize=8,
        frameon=False,
    )
    figure.savefig(OUTPUT / "fig2_paired.png", dpi=300, bbox_inches="tight")
    figure.savefig(OUTPUT / "fig2_paired.pdf", bbox_inches="tight")
    plt.close(figure)

    rows = []
    for (model, condition), boxes in predictions.items():
        for box in boxes:
            rows.append(
                {
                    "image": EXAMPLE,
                    "model": model,
                    "seed": 0,
                    "condition": condition,
                    **box,
                }
            )
    if rows:
        write_csv(OUTPUT / "fig2_predictions.csv", rows)


def evaluate_example(
    jobs: list[Evaluation], datasets: dict[str, Path], model_factory
) -> None:
    image_paths = original_example_images(datasets)
    label = DATASET / "labels" / "val" / f"{EXAMPLE}.txt"
    labels = read_labels(label)
    inputs = {}
    for condition, image in image_paths.items():
        root = OUTPUT / "fig2_inputs" / condition
        images_dir, labels_dir = root / "images", root / "labels"
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(image, images_dir / image.name)
        shutil.copyfile(label, labels_dir / label.name)
        data_yaml = root / "dataset.yaml"
        with atomic_text(data_yaml) as file:
            yaml.safe_dump(
                {
                    "train": (DATASET / "images" / "train").as_posix(),
                    "val": images_dir.as_posix(),
                    "names": list(CLASSES),
                },
                file,
                sort_keys=False,
            )
        inputs[condition] = data_yaml

    predictions = {}
    for job in jobs:
        if job.seed != 0 or job.condition not in inputs:
            continue
        case = Evaluation(
            job.model,
            job.seed,
            job.condition,
            job.weight,
            inputs[job.condition],
            OUTPUT / "fig2_inputs",
        )
        _, detected = collect_predictions(case, model_factory, example_only=True)
        boxes = detected.get(EXAMPLE, np.empty((0, 6)))
        _, unmatched, wrong_class = prediction_errors(labels, boxes)
        predictions[job.model, job.condition] = case_boxes(
            boxes, unmatched, wrong_class
        )
        print(
            f"Captured Fig. 2 predictions for {job.model} {job.condition}.", flush=True
        )
    save_figure(image_paths, labels, predictions)


def summarize(rows: list[dict], group_keys: tuple[str, ...]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in group_keys)].append(row)
    summary = []
    for key, group in groups.items():
        result = {**dict(zip(group_keys, key, strict=True)), "n_seeds": len(group)}
        for field in group[0]:
            if field == "seed" or field in group_keys:
                continue
            values = [row[field] for row in group if row[field] != ""]
            result[f"{field}_mean"] = mean(values) if values else ""
            result[f"{field}_sd"] = stdev(values) if len(values) > 1 else ""
            result[f"{field}_n"] = len(values)
        summary.append(result)
    return summary


def add_clean_drop(rows: list[dict], paired_keys: tuple[str, ...], metric: str) -> None:
    clean = {
        tuple(row[key] for key in paired_keys): row[metric]
        for row in rows
        if row["condition"] == "clean"
    }
    for row in rows:
        baseline = clean.get(tuple(row[key] for key in paired_keys))
        score = row[metric]
        row[f"{metric}_drop_from_clean"] = (
            baseline - score if baseline not in (None, "") and score != "" else ""
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--figure-only",
        action="store_true",
        help="Render the seed-0 Fig. 2 case for all models.",
    )
    mode.add_argument(
        "--smoke-test",
        action="store_true",
        help="Analyze just YOLOv8n seed 0 on the legacy noise set.",
    )
    args = parser.parse_args()
    datasets = analysis_datasets()
    jobs = build_jobs(datasets, OUTPUT)
    model_factory, runtime = validator_runtime()

    with evaluation_lock(OUTPUT):
        if args.figure_only:
            evaluate_example(jobs, datasets, model_factory)
            return

        cutoffs = area_cutoffs(split_sizes("train"))
        validation = split_sizes("val")
        if len(validation) != 2051 or EXAMPLE not in validation:
            raise RuntimeError(
                "Expected the official validation split with the Fig. 2 example."
            )
        protocol = {
            "confidence_gt": CONFIDENCE,
            "iou_gt": MATCH_IOU,
            "area_cutoffs_px2": cutoffs,
            "area_groups": list(SIZE_GROUPS),
            "method": "descending IoU one-to-one matching",
            "validator": CAPTURE_ARGS,
            "runtime": runtime,
        }
        with atomic_text(OUTPUT / "protocol.json") as file:
            json.dump(protocol, file, indent=2)
        print(f"Training box area quartiles Q25 and Q75 (px²): {cutoffs}", flush=True)

        selected = {
            job.tag
            for job in jobs
            if not args.smoke_test or job.tag == "YOLOv8n_s0_noise"
        }
        reports = {}
        for job in jobs:
            inputs = {
                "weights": file_identity(job.weight),
                "data": file_identity(job.data),
            }
            previous = (
                json.loads(job.record_path.read_text(encoding="utf-8"))
                if job.record_path.is_file()
                else None
            )
            if (
                previous is not None
                and previous["inputs"] == inputs
                and previous["protocol"] == protocol
            ):
                reports[job.tag] = previous["results"]
            elif job.tag in selected:
                results = analyze_case(job, model_factory, validation, cutoffs)
                reports[job.tag] = results
                with atomic_text(job.record_path) as file:
                    json.dump(
                        {"inputs": inputs, "protocol": protocol, "results": results},
                        file,
                        allow_nan=False,
                    )
                print(f"[{len(reports)}/{len(jobs)}] Analyzed {job.tag}.", flush=True)

        size_rows = [row for r in reports.values() for row in r["size"]]
        ap_rows = [row for r in reports.values() for row in r["ap"]]
        add_clean_drop(size_rows, ("model", "seed", "class", "size"), "recall")
        add_clean_drop(ap_rows, ("model", "seed", "class"), "ap50_95")
        groups = {
            "size_recall": (size_rows, ("model", "condition", "class", "size")),
            "class_ap": (ap_rows, ("model", "condition", "class")),
            "cfo_errors": (
                [r["cfo"] for r in reports.values()],
                ("model", "condition"),
            ),
        }
        for name, (rows, keys) in groups.items():
            write_csv(OUTPUT / f"{name}_by_seed.csv", rows)
            if len(reports) == len(jobs):
                write_csv(OUTPUT / f"{name}_summary.csv", summarize(rows, keys))

        if len(reports) == len(jobs):
            predictions = {
                (job.model, job.condition): reports[job.tag]["example"]
                for job in jobs
                if job.seed == 0 and job.condition in EXAMPLE_CONDITIONS
            }
            save_figure(
                original_example_images(datasets), validation[EXAMPLE][0], predictions
            )
        print(
            f"Saved {len(reports)}/{len(jobs)} failure analyses under {OUTPUT}.",
            flush=True,
        )


if __name__ == "__main__":
    main()
