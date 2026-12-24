"""Train the nano baselines for seeds 0, 1, and 2 in order."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

from run_yolo8_11_26 import DEFAULT_DATASET, validate_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = PROJECT_ROOT / "experiment"
DATASET = DEFAULT_DATASET
TRAIN_DATA = EXPERIMENT / "robust_sets" / "train_dataset.yaml"
WEIGHTS = tuple(EXPERIMENT / f"{model}.pt" for model in ("yolov8n", "yolo11n", "yolo26n"))
SEEDS = (0, 1, 2)
EPOCHS = 100
IMAGE_SIZE = 320
BATCH = 32
WORKERS = 2
DEVICE = 0


def is_complete(run_dir: Path) -> bool:
    results = run_dir / "results.csv"
    if not results.is_file() or not (run_dir / "weights" / "best.pt").is_file():
        return False

    with results.open(newline="", encoding="utf-8") as file:
        return sum(1 for _ in csv.DictReader(file)) >= EPOCHS


def run_training(
    weights: tuple[Path, ...],
    seeds: tuple[int, ...],
    runs_root: Path,
    *,
    batch: int = BATCH,
    check_only: bool = False,
) -> None:
    for path in (TRAIN_DATA, *weights):
        if not path.is_file():
            raise FileNotFoundError(path)
    validate_dataset(DATASET)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(EXPERIMENT / "ultralytics_config"))
    import torch
    from ultralytics import YOLO

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA build of PyTorch and check the GPU driver.")

    print(f"Seeds {', '.join(map(str, seeds))} on {torch.cuda.get_device_name(DEVICE)}", flush=True)
    print(f"Epochs: {EPOCHS}, imgsz: {IMAGE_SIZE}, batch: {batch}", flush=True)
    print(f"Output root: {runs_root}", flush=True)

    for seed in seeds:
        output = runs_root / f"s{seed}"
        for checkpoint in weights:
            run_dir = output / checkpoint.stem
            if is_complete(run_dir):
                print(f"Skipping completed run: {run_dir}", flush=True)
                continue
            if check_only:
                status = "Incomplete run exists" if run_dir.exists() else "Pending training"
                print(f"{status}: {run_dir}", flush=True)
                continue

            model = YOLO(str(checkpoint))
            try:
                run_dir.mkdir(parents=True, exist_ok=False)
            except FileExistsError as error:
                raise RuntimeError(f"An incomplete run already exists at {run_dir}. Its outputs were preserved.") from error

            print(f"Training {checkpoint.stem} with seed {seed}", flush=True)
            model.train(
                data=str(TRAIN_DATA),
                epochs=EPOCHS,
                imgsz=IMAGE_SIZE,
                batch=batch,
                workers=WORKERS,
                device=DEVICE,
                seed=seed,
                deterministic=True,
                amp=True,
                optimizer="auto",
                project=str(output),
                name=checkpoint.stem,
                exist_ok=True,
            )
            if not is_complete(run_dir):
                raise RuntimeError(f"Expected {EPOCHS} completed epochs and best.pt under {run_dir}.")

    if check_only:
        print("Checks passed. Training was not started.", flush=True)
    else:
        print(f"All requested training runs are complete: {runs_root}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Train only this seed. Defaults to all three seeds.")
    parser.add_argument("--check-only", action="store_true", help="Check inputs, GPU, and run status without training.")
    args = parser.parse_args()
    seeds = SEEDS if args.seed is None else (args.seed,)
    run_training(WEIGHTS, seeds, EXPERIMENT / "benchmark" / "runs", check_only=args.check_only)


if __name__ == "__main__":
    main()
