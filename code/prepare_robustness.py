"""Create deterministic PCB robustness evaluation sets without changing labels."""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

import cv2
import numpy as np


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="DsPCBSD+ Data_YOLO directory")
    parser.add_argument("--output", type=Path, default=Path("robust_sets"), help="Output directory")
    parser.add_argument("--noise-sigma", type=float, default=20.0, help="Gaussian noise standard deviation on [0, 255]")
    parser.add_argument("--dark-factor", type=float, default=0.55, help="Multiplicative factor for dark images")
    parser.add_argument("--bright-factor", type=float, default=1.45, help="Multiplicative factor for bright images")
    parser.add_argument("--blur-kernel", type=int, default=9, help="Odd horizontal motion-blur kernel size")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def stable_seed(path: Path, seed: int) -> int:
    digest = hashlib.sha256(f"{seed}:{path.as_posix()}".encode()).digest()
    return int.from_bytes(digest[:8], "little")


def add_noise(image: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    noise = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    return np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def change_illumination(image: np.ndarray, rng: np.random.Generator, dark: float, bright: float) -> np.ndarray:
    factor = dark if rng.random() < 0.5 else bright
    return cv2.convertScaleAbs(image, alpha=factor, beta=0)


def add_motion_blur(image: np.ndarray, kernel_size: int) -> np.ndarray:
    if kernel_size < 3 or kernel_size % 2 == 0:
        raise ValueError("--blur-kernel must be an odd integer >= 3")
    kernel = np.zeros((kernel_size, kernel_size), dtype=np.float32)
    kernel[kernel_size // 2, :] = 1.0 / kernel_size
    return cv2.filter2D(image, -1, kernel)


def write_yaml(path: Path, train_images: Path, val_images: Path, names: list[str]) -> None:
    quoted_names = ", ".join(f"'{name}'" for name in names)
    path.write_text(
        f"train: {train_images.as_posix()}\nval: {val_images.as_posix()}\nnc: {len(names)}\nnames: [{quoted_names}]\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    source_images = dataset / "images" / "val"
    source_labels = dataset / "labels" / "val"
    train_images = dataset / "images" / "train"
    if not source_images.is_dir() or not source_labels.is_dir() or not train_images.is_dir():
        raise FileNotFoundError(f"Expected images/train, images/val, and labels/val under {dataset}")

    image_paths = sorted(path for path in source_images.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
    if not image_paths:
        raise FileNotFoundError(f"No validation images found under {source_images}")

    names = ["SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO"]
    variants = ("clean", "noise", "illumination", "blur")
    output = args.output.resolve()
    for variant in variants:
        (output / variant / "images").mkdir(parents=True, exist_ok=True)
        (output / variant / "labels").mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        relative = image_path.relative_to(source_images)
        label_relative = relative.with_suffix(".txt")
        label_path = source_labels / label_relative
        if not label_path.is_file():
            raise FileNotFoundError(f"Missing label for {image_path}: {label_path}")

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"OpenCV could not read {image_path}")
        rng = np.random.default_rng(stable_seed(relative, args.seed))
        outputs = {
            "clean": image,
            "noise": add_noise(image, rng, args.noise_sigma),
            "illumination": change_illumination(image, rng, args.dark_factor, args.bright_factor),
            "blur": add_motion_blur(image, args.blur_kernel),
        }
        for variant, variant_image in outputs.items():
            destination_image = output / variant / "images" / relative
            destination_label = output / variant / "labels" / label_relative
            destination_image.parent.mkdir(parents=True, exist_ok=True)
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(destination_image), variant_image):
                raise OSError(f"Failed to write {destination_image}")
            shutil.copy2(label_path, destination_label)

    for variant in variants:
        write_yaml(output / variant / "dataset.yaml", train_images, output / variant / "images", names)
    write_yaml(output / "train_dataset.yaml", train_images, source_images, names)
    print(f"Created {len(image_paths)} images x {len(variants)} conditions under {output}")


if __name__ == "__main__":
    main()
