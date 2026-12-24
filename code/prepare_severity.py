"""Prepare and validate the graded-severity datasets without training or inference."""

from __future__ import annotations

from pathlib import Path

import cv2
import yaml

from evaluate_baseline import CLASSES, atomic_text, evaluation_lock
from prepare_robustness import IMAGE_SUFFIXES, add_motion_blur
from train_nano import DATASET, EXPERIMENT


OUTPUT = EXPERIMENT / "benchmark" / "severity_sets"
BLUR_LEVELS = (3, 5, 7, 9, 11)
ILLUM_LEVELS = (0.40, 0.55, 0.70, 1.30, 1.45, 1.60)
LEVELS = {
    "noise": ((0, "clean"), *((sigma, f"noise_s{sigma:02d}") for sigma in (5, 10, 15, 20, 25))),
    "blur": ((1, "clean"), *((k, "blur" if k == 9 else f"blur_k{k:02d}") for k in BLUR_LEVELS)),
    "illumination": ((1.00, "clean"), *((alpha, f"illum_a{alpha:.2f}".replace(".", "")) for alpha in ILLUM_LEVELS)),
}
NEW_BLUR = {name: k for k, name in LEVELS["blur"] if name.startswith("blur_k")}
NEW_ILLUM = {name: alpha for alpha, name in LEVELS["illumination"] if name != "clean"}
JPEG_OPTIONS = [cv2.IMWRITE_JPEG_QUALITY, 95]


def dataset_yamls() -> dict[str, Path]:
    legacy = EXPERIMENT / "robust_sets"
    return {
        "clean": legacy / "clean" / "dataset.yaml",
        **{
            name: OUTPUT / name / "data.yaml"  # written by prepare_graded_noise.py
            for _, name in LEVELS["noise"] if name != "clean"
        },
        "blur": legacy / "blur" / "dataset.yaml",
        **{name: OUTPUT / name / "dataset.yaml" for name in (*NEW_BLUR, *NEW_ILLUM)},
    }


def source_paths() -> dict[Path, Path]:
    source = DATASET / "images" / "val"
    paths = {
        file.relative_to(source): file
        for file in sorted(source.rglob("*"))
        if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES
    }
    if len(paths) != 2051:
        raise RuntimeError(f"Expected 2,051 original validation images under {source}.")
    return paths


def generate_missing(paths: dict[Path, Path]) -> None:
    pending = [name for name in (*NEW_BLUR, *NEW_ILLUM) if not (OUTPUT / name / "dataset.yaml").is_file()]
    if not pending:
        return

    for relative, source in paths.items():
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV could not read {source}.")
        label_relative = relative.with_suffix(".txt")
        label = (DATASET / "labels" / "val" / label_relative).read_bytes()
        for name in pending:
            if name in NEW_BLUR:
                transformed = add_motion_blur(image, NEW_BLUR[name])
            else:
                transformed = cv2.convertScaleAbs(image, alpha=NEW_ILLUM[name], beta=0)
            destination = OUTPUT / name / "images" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination), transformed, JPEG_OPTIONS):
                raise OSError(f"Could not write {destination}.")
            label_destination = OUTPUT / name / "labels" / label_relative
            label_destination.parent.mkdir(parents=True, exist_ok=True)
            label_destination.write_bytes(label)

    for name in pending:
        root = OUTPUT / name
        data = {
            "train": (DATASET / "images" / "train").as_posix(),
            "val": (root / "images").as_posix(),
            "names": list(CLASSES),
        }
        with atomic_text(root / "dataset.yaml") as file:
            yaml.safe_dump(data, file, sort_keys=False)
        print(f"Created {name}: {len(paths)} paired images and labels.", flush=True)


def validate_sets(paths: dict[Path, Path]) -> None:
    sizes = {}
    labels = {}
    for relative, source in paths.items():
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV could not read {source}.")
        sizes[relative] = image.shape
        label = relative.with_suffix(".txt")
        labels[label] = (DATASET / "labels" / "val" / label).read_bytes()

    for name, data_path in dataset_yamls().items():
        data = yaml.safe_load(data_path.read_text(encoding="utf-8"))
        names = data["names"]
        if tuple(names[i] for i in range(len(names))) != CLASSES:
            raise ValueError(f"Unexpected classes in {data_path}.")
        root = Path(data.get("path", data_path.parent))
        images_dir = root / data["val"]
        relative_val = images_dir.relative_to(root)
        if relative_val.parts[0] != "images":
            raise ValueError(f"Expected the validation path under images in {data_path}.")
        labels_dir = root / "labels" / Path(*relative_val.parts[1:])
        image_paths = {
            p.relative_to(images_dir): p
            for p in images_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        }
        label_paths = {p.relative_to(labels_dir): p for p in labels_dir.rglob("*.txt") if p.is_file()}
        if image_paths.keys() != sizes.keys() or label_paths.keys() != labels.keys():
            raise RuntimeError(f"Image or label inventory differs from the official validation split: {name}.")
        for relative, image_path in image_paths.items():
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None or image.shape != sizes[relative]:
                raise RuntimeError(f"Unreadable image or unexpected dimensions: {image_path}.")
        for relative, label_path in label_paths.items():
            if label_path.read_bytes() != labels[relative]:
                raise RuntimeError(f"Label differs from the official annotation: {label_path}.")
        print(f"Verified {name}: {len(paths)} images, original dimensions and identical labels.", flush=True)


def main() -> None:
    paths = source_paths()
    with evaluation_lock(OUTPUT):
        generate_missing(paths)
        validate_sets(paths)


if __name__ == "__main__":
    main()
