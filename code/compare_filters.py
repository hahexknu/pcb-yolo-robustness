"""Preliminary filter screening: six inference-time filters on the sigma=20 conference noise set.

Uses the seed-0 conference checkpoints from run_yolo8_11_26.py (experiment/runs) by default.
Filtered images are stored as JPEG (quality 95), as in the original screening.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import yaml

from evaluate_baseline import (
    CLASSES,
    MODELS,
    Evaluation,
    atomic_text,
    evaluation_lock,
    read_record,
    run_jobs,
    validator_runtime,
    write_csv,
)
from evaluate_denoise import BASE_SETS, read_image
from prepare_severity import JPEG_OPTIONS, source_paths
from train_nano import DATASET, EXPERIMENT


OUTPUT = EXPERIMENT / "benchmark" / "filter_screening"
FILTERS = {
    "gauss3": lambda x: cv2.GaussianBlur(x, (3, 3), 0),
    "gauss5": lambda x: cv2.GaussianBlur(x, (5, 5), 0),
    "median3": lambda x: cv2.medianBlur(x, 3),
    "median5": lambda x: cv2.medianBlur(x, 5),
    "bilateral": lambda x: cv2.bilateralFilter(x, 5, 50, 50),
    "nlm": lambda x: cv2.fastNlMeansDenoisingColored(x, None, 10, 10, 7, 21),
}


def prepare_sets() -> tuple[dict[str, Path], list[dict]]:
    originals = source_paths()
    datasets = {"clean": BASE_SETS / "train_dataset.yaml", "noise": BASE_SETS / "noise" / "dataset.yaml"}
    sources = {"clean": DATASET / "images" / "val", "noise": BASE_SETS / "noise" / "images"}
    timing = []
    for name, function in FILTERS.items():
        for condition, folder in sources.items():
            root = OUTPUT / "sets" / f"{condition}_{name}"
            datasets[root.name] = root / "dataset.yaml"
            if datasets[root.name].is_file():
                continue
            elapsed = 0.0
            for relative in originals:
                image = read_image(folder / relative)
                start = perf_counter()
                filtered = function(image)
                elapsed += perf_counter() - start
                target = root / "images" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if not cv2.imwrite(str(target), filtered, JPEG_OPTIONS):
                    raise OSError(f"Could not write {target}.")
                label = relative.with_suffix(".txt")
                target_label = root / "labels" / label
                target_label.parent.mkdir(parents=True, exist_ok=True)
                target_label.write_bytes((DATASET / "labels" / "val" / label).read_bytes())
            with atomic_text(datasets[root.name]) as file:
                yaml.safe_dump(
                    {
                        "train": (DATASET / "images" / "train").as_posix(),
                        "val": (root / "images").as_posix(),
                        "names": list(CLASSES),
                    },
                    file,
                    sort_keys=False,
                )
            timing.append({"set": root.name, "filter_cpu_ms_per_image": 1000 * elapsed / len(originals)})
            print(f"Created {root.name}", flush=True)
    return datasets, timing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=EXPERIMENT / "runs", help="Folder with <model>/weights/best.pt")
    parser.add_argument("--prepare-only", action="store_true", help="Generate the filtered images without inference.")
    args = parser.parse_args()

    with evaluation_lock(OUTPUT):
        datasets, timing = prepare_sets()
        if timing:
            write_csv(OUTPUT / "filter_timing.csv", timing)
        if args.prepare_only:
            return
        jobs = [
            Evaluation(model, 0, condition, args.runs.resolve() / stem / "weights" / "best.pt", data, OUTPUT)
            for model, stem in MODELS.items()
            for condition, data in datasets.items()
        ]
        model_factory, runtime = validator_runtime()
        run_jobs(jobs, model_factory, runtime)
        maps = {(j.model, j.condition): read_record(j, runtime)["overall"]["map50_95"] for j in jobs}
        rows = []
        for model in MODELS:
            clean, noise = maps[model, "clean"], maps[model, "noise"]
            for name in FILTERS:
                rows.append({
                    "model": model,
                    "filter": name,
                    "clean_map_change": maps[model, f"clean_{name}"] - clean,
                    "noise_map_gain": maps[model, f"noise_{name}"] - noise,
                    "recovered_loss_percent": 100 * (maps[model, f"noise_{name}"] - noise) / (clean - noise),
                })
        write_csv(OUTPUT / "filter_screening.csv", rows)
        print(f"Saved the filter screening under {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
