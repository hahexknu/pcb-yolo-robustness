"""Create the graded Gaussian-noise validation sets (sigma = 5, 10, 15, 20, 25; realization r0).

Each image has its own deterministic noise draw, seeded from sigma and the file name.
"""

from __future__ import annotations

from hashlib import sha256

import cv2
import numpy as np
import yaml

from evaluate_baseline import CLASSES, atomic_text, evaluation_lock
from prepare_severity import JPEG_OPTIONS, OUTPUT, source_paths
from train_nano import DATASET


SIGMAS = (5, 10, 15, 20, 25)


def noise_jpeg(image: np.ndarray, sigma: int, realization: int, name: str) -> bytes:
    key = f"gauss|{sigma}|{name}"
    if realization:
        key += f"|realization={realization}"
    digest = sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[: 16 if realization else 4], "big")
    rng = np.random.default_rng(seed)
    pixels = image.astype(np.float32) + rng.normal(0.0, sigma, image.shape).astype(
        np.float32
    )
    transformed = np.clip(np.rint(pixels), 0, 255).astype(np.uint8)
    ok, encoded = cv2.imencode(".jpg", transformed, JPEG_OPTIONS)
    if not ok:
        raise OSError(
            f"Could not JPEG-encode {name} at sigma={sigma}, realization={realization}."
        )
    return encoded.tobytes()


def main() -> None:
    paths = source_paths()
    with evaluation_lock(OUTPUT):
        for sigma in SIGMAS:
            root = OUTPUT / f"noise_s{sigma:02d}"
            if (root / "data.yaml").is_file():
                print(f"Exists, skipped: {root}", flush=True)
                continue
            for relative, source in paths.items():
                image = cv2.imdecode(np.fromfile(source, dtype=np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    raise ValueError(f"OpenCV could not read {source}.")
                target = root / "images" / "val" / relative.with_suffix(".jpg")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(noise_jpeg(image, sigma, 0, relative.name))
                label = relative.with_suffix(".txt")
                target_label = root / "labels" / "val" / label
                target_label.parent.mkdir(parents=True, exist_ok=True)
                target_label.write_bytes((DATASET / "labels" / "val" / label).read_bytes())
            with atomic_text(root / "data.yaml") as file:
                yaml.safe_dump(
                    {"path": root.as_posix(), "train": "images/val", "val": "images/val", "names": list(CLASSES)},
                    file,
                    sort_keys=False,
                )
            print(f"Created {root.name}: {len(paths)} images.", flush=True)


if __name__ == "__main__":
    main()
