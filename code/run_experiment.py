"""Train matched YOLO baselines and evaluate clean/corrupted PCB sets."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = PROJECT_ROOT / "experiment"
os.environ.setdefault("YOLO_CONFIG_DIR", str(EXPERIMENT_ROOT / "ultralytics_config"))

from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path, required=True, help="Original clean training dataset YAML")
    parser.add_argument("--robust-sets", type=Path, required=True, help="Directory created by prepare_robustness.py")
    parser.add_argument(
        "--models",
        nargs="+",
        default=[str(EXPERIMENT_ROOT / name) for name in ("yolov8n.pt", "yolo11n.pt", "yolo26n.pt")],
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--project", type=Path, default=EXPERIMENT_ROOT / "runs")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Resume selected models from their existing last.pt files")
    mode.add_argument("--skip-train", action="store_true", help="Evaluate existing best.pt files in the project directory")
    return parser.parse_args()


def model_name(checkpoint: str) -> str:
    return Path(checkpoint).stem


def main() -> None:
    args = parse_args()
    project = args.project.resolve()
    project.mkdir(parents=True, exist_ok=True)
    conditions = ("clean", "noise", "illumination", "blur")
    output_csv = project / "robustness_results.csv"
    selected_models = {model_name(checkpoint) for checkpoint in args.models}
    rows: list[dict[str, float | str]] = []
    if output_csv.is_file():
        with output_csv.open(newline="", encoding="utf-8") as file:
            rows.extend(row for row in csv.DictReader(file) if row["model"] not in selected_models)

    for checkpoint in args.models:
        name = model_name(checkpoint)
        best = project / name / "weights" / "best.pt"
        last = project / name / "weights" / "last.pt"
        if not args.skip_train:
            if args.resume:
                if not last.is_file():
                    raise FileNotFoundError(f"Missing resume checkpoint: {last}")
                YOLO(str(last)).train(
                    resume=True,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    workers=args.workers,
                )
            else:
                model = YOLO(checkpoint)
                model.train(
                    data=str(args.train_data.resolve()),
                    epochs=args.epochs,
                    imgsz=args.imgsz,
                    batch=args.batch,
                    device=args.device,
                    workers=args.workers,
                    seed=args.seed,
                    deterministic=True,
                    project=str(project),
                    name=name,
                    exist_ok=True,
                )
        if not best.is_file():
            raise FileNotFoundError(f"Missing trained weights: {best}")

        model = YOLO(str(best))
        model_rows = []
        for condition in conditions:
            data = args.robust_sets.resolve() / condition / "dataset.yaml"
            metrics = model.val(
                data=str(data),
                imgsz=args.imgsz,
                batch=args.batch,
                device=args.device,
                workers=args.workers,
                plots=True,
                project=str(project / "validation"),
                name=f"{name}_{condition}",
                exist_ok=True,
            )
            row = {
                "model": name,
                "condition": condition,
                "precision": float(metrics.box.mp),
                "recall": float(metrics.box.mr),
                "map50": float(metrics.box.map50),
                "map50_95": float(metrics.box.map),
                "inference_ms_per_image": float(metrics.speed["inference"]),
            }
            model_rows.append(row)
            rows.append(row)

        clean_map = float(model_rows[0]["map50_95"])
        for row in model_rows:
            corrupted_map = float(row["map50_95"])
            row["absolute_drop"] = clean_map - corrupted_map
            row["retention_percent"] = 100.0 * corrupted_map / clean_map if clean_map else 0.0

        with output_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Updated {output_csv}")


if __name__ == "__main__":
    main()
