"""Train the three L detectors on DsPCBSD+ with seeds 0, 1, and 2 by default."""

import argparse

from train_nano import BATCH, EXPERIMENT, SEEDS, run_training


MODELS = ("yolov8l", "yolo11l", "yolo26l")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=MODELS,
        help="Train only this detector. Defaults to all three in order.",
    )
    seeds_group = parser.add_mutually_exclusive_group()
    seeds_group.add_argument(
        "--seed",
        type=int,
        choices=SEEDS,
        help="Run only this seed (default: all three).",
    )
    seeds_group.add_argument(
        "--all-seeds",
        dest="seed",
        action="store_const",
        const=None,
        help="Run seeds 0, 1, and 2 sequentially (also the default).",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=BATCH,
        help=f"Training batch size (default: {BATCH}).",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Validate inputs and list runs without training.",
    )
    args = parser.parse_args()
    if args.batch < 1:
        parser.error("--batch must be a positive integer.")

    models = (args.model,) if args.model else MODELS
    weights = tuple(EXPERIMENT / f"{model}.pt" for model in models)
    seeds = SEEDS if args.seed is None else (args.seed,)
    output_name = "runs_l" if args.batch == BATCH else f"runs_l_batch{args.batch}"
    run_training(
        weights,
        seeds,
        EXPERIMENT / "benchmark" / output_name,
        batch=args.batch,
        check_only=args.check_only,
    )


if __name__ == "__main__":
    main()
