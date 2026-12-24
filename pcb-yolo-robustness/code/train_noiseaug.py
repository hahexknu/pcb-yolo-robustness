"""Train noise-augmented nano baselines (YOLOv8n, YOLO11n, YOLO26n) for seeds 0, 1, and 2.

All settings match train_nano.py; the only addition is training-time Gaussian noise
from noise_aug.py. Outputs go to experiment/benchmark/runs_noiseaug.
"""

from __future__ import annotations

import argparse
import json

import noise_aug  # Keep at module top level: Windows dataloader workers re-run this import.
from train_nano import EXPERIMENT, SEEDS, WEIGHTS, run_training

RUNS = EXPERIMENT / "benchmark" / "runs_noiseaug"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Train only this seed. Defaults to all three seeds.")
    parser.add_argument("--check-only", action="store_true", help="Check inputs, GPU, and run status without training.")
    args = parser.parse_args()

    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "noise_aug_config.json").write_text(
        json.dumps(
            {
                "p": noise_aug.NOISE_P,
                "sigma_range": list(noise_aug.SIGMA_RANGE),
                "jpeg_quality": 95,
                "order": "native-res gaussian noise -> rint/clip 0-255 -> JPEG95 -> bilinear resize",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    seeds = SEEDS if args.seed is None else (args.seed,)
    run_training(WEIGHTS, seeds, RUNS, check_only=args.check_only)


if __name__ == "__main__":
    main()
