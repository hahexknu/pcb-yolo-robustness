"""One-shot DsPCBSD+ robustness experiment for YOLOv8n, YOLO11n, and YOLO26n."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
EXPECTED_COUNTS = {"train": 8208, "val": 2051}
CONDITIONS = ("clean", "noise", "illumination", "blur")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "experiment"
# DsPCBSD+ Data_YOLO folder: set DSPCBSD_DATASET, or unpack it to <repository>/data/Data_YOLO.
DEFAULT_DATASET = Path(os.environ.get("DSPCBSD_DATASET", PROJECT_ROOT / "data" / "Data_YOLO")).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--weights-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preflight-only", action="store_true", help="Validate data, runtime, and GPU without training")
    return parser.parse_args()


def image_files(path: Path) -> list[Path]:
    return sorted(file for file in path.rglob("*") if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES)


def validate_dataset(dataset: Path) -> None:
    for split, expected in EXPECTED_COUNTS.items():
        images_dir = dataset / "images" / split
        labels_dir = dataset / "labels" / split
        images = image_files(images_dir)
        labels = sorted(labels_dir.rglob("*.txt"))
        if len(images) != expected or len(labels) != expected:
            raise RuntimeError(
                f"{split}: expected {expected} images and labels, found {len(images)} images and {len(labels)} labels"
            )
        image_stems = {file.relative_to(images_dir).with_suffix("") for file in images}
        label_stems = {file.relative_to(labels_dir).with_suffix("") for file in labels}
        if image_stems != label_stems:
            missing_labels = sorted(image_stems - label_stems)[:5]
            missing_images = sorted(label_stems - image_stems)[:5]
            raise RuntimeError(f"{split}: unmatched files; missing labels={missing_labels}, missing images={missing_images}")
    print("Dataset preflight passed: train=8208, val=2051, image/label stems match.", flush=True)


def robust_sets_ready(path: Path) -> bool:
    for condition in CONDITIONS:
        if len(image_files(path / condition / "images")) != EXPECTED_COUNTS["val"]:
            return False
        if len(list((path / condition / "labels").rglob("*.txt"))) != EXPECTED_COUNTS["val"]:
            return False
        if not (path / condition / "dataset.yaml").is_file():
            return False
    return (path / "train_dataset.yaml").is_file()


def run(command: list[str], *, cwd: Path, env: dict[str, str]) -> None:
    print("\nRUN:", subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=cwd, env=env, check=True)


def validate_runtime(*, cwd: Path, env: dict[str, str]) -> None:
    code = (
        "import cv2, torch, ultralytics; "
        "assert torch.cuda.is_available(), 'CUDA is not available'; "
        "print('Runtime preflight passed:', "
        "'OpenCV=' + cv2.__version__, "
        "'PyTorch=' + torch.__version__, "
        "'Ultralytics=' + ultralytics.__version__, "
        "'GPU=' + torch.cuda.get_device_name(0))"
    )
    run([sys.executable, "-c", code], cwd=cwd, env=env)


def write_summary(csv_path: Path, output: Path) -> None:
    with csv_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    by_model: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)

    lines = [
        "# YOLOv8n / YOLO11n / YOLO26n Robustness Results",
        "",
        "| Model | Clean mAP50-95 | Noise | Illumination | Blur | Mean retention | Inference ms/image |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model, model_rows in by_model.items():
        indexed = {row["condition"]: row for row in model_rows}
        retentions = [float(indexed[name]["retention_percent"]) for name in CONDITIONS[1:]]
        clean = indexed["clean"]
        lines.append(
            f"| {model} | {float(clean['map50_95']):.4f} | "
            f"{float(indexed['noise']['map50_95']):.4f} | "
            f"{float(indexed['illumination']['map50_95']):.4f} | "
            f"{float(indexed['blur']['map50_95']):.4f} | "
            f"{sum(retentions) / len(retentions):.2f}% | "
            f"{float(clean['inference_ms_per_image']):.3f} |"
        )
    lines.extend(
        [
            "",
            f"Raw results: `{csv_path}`",
            "",
            "Mean retention is the arithmetic mean of Noise, Illumination, and Blur retention percentages.",
        ]
    )
    (output / "RESULTS_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    output = args.output.resolve()
    weights_dir = args.weights_dir.resolve()
    robust_sets = output / "robust_sets"
    project = output / "runs"
    config_dir = output / "ultralytics_config"
    output.mkdir(parents=True, exist_ok=True)
    config_dir.mkdir(parents=True, exist_ok=True)

    experiment_dir = Path(__file__).resolve().parent
    prepare_script = experiment_dir / "prepare_robustness.py"
    experiment_script = experiment_dir / "run_experiment.py"
    checkpoints = [weights_dir / name for name in ("yolov8n.pt", "yolo11n.pt", "yolo26n.pt")]
    for required in (prepare_script, experiment_script, *checkpoints):
        if not required.is_file():
            raise FileNotFoundError(required)

    env = os.environ.copy()
    env["YOLO_CONFIG_DIR"] = str(config_dir)
    env["PYTHONUNBUFFERED"] = "1"

    validate_dataset(dataset)
    validate_runtime(cwd=output, env=env)
    if args.preflight_only:
        print("Preflight-only mode complete; no robust sets or training outputs were created.", flush=True)
        return
    if robust_sets_ready(robust_sets):
        print(f"Robust sets already complete; reusing {robust_sets}", flush=True)
    else:
        run(
            [
                sys.executable,
                str(prepare_script),
                "--dataset",
                str(dataset),
                "--output",
                str(robust_sets),
                "--noise-sigma",
                "20",
                "--dark-factor",
                "0.55",
                "--bright-factor",
                "1.45",
                "--blur-kernel",
                "9",
                "--seed",
                str(args.seed),
            ],
            cwd=output,
            env=env,
        )

    run(
        [
            sys.executable,
            str(experiment_script),
            "--train-data",
            str(robust_sets / "train_dataset.yaml"),
            "--robust-sets",
            str(robust_sets),
            "--models",
            *[str(checkpoint) for checkpoint in checkpoints],
            "--epochs",
            str(args.epochs),
            "--imgsz",
            str(args.imgsz),
            "--batch",
            str(args.batch),
            "--device",
            args.device,
            "--workers",
            str(args.workers),
            "--seed",
            str(args.seed),
            "--project",
            str(project),
        ],
        cwd=output,
        env=env,
    )

    results = project / "robustness_results.csv"
    if not results.is_file():
        raise FileNotFoundError(results)
    write_summary(results, output)
    print(f"\nCOMPLETE: {output / 'RESULTS_SUMMARY.md'}", flush=True)


if __name__ == "__main__":
    main()
