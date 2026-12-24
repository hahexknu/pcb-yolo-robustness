"""Run the baseline failure analysis unchanged on the noise-augmented checkpoints.

Reuses analyze_failures.py (same conditions, conf>0.25, IoU>0.45 matching and
training-set Q25/Q75 area cutoffs) but reads weights from experiment/benchmark/runs_noiseaug
and writes only to experiment/benchmark/failure_analysis_noiseaug. The Fig. 2 example is skipped.
"""

from __future__ import annotations

import analyze_failures as afj
import evaluate_baseline
from train_nano import EXPERIMENT

RUNS_NOISEAUG = EXPERIMENT / "benchmark" / "runs_noiseaug"
OUTPUT_NOISEAUG = EXPERIMENT / "benchmark" / "failure_analysis_noiseaug"


def build_noiseaug_jobs(datasets, output):
    return evaluate_baseline.build_jobs(datasets, output, runs=RUNS_NOISEAUG)


def skip_figure(*_args, **_kwargs) -> None:
    print("Skipping the Fig. 2 example for the noise-augmented analysis.", flush=True)


afj.OUTPUT = OUTPUT_NOISEAUG
afj.build_jobs = build_noiseaug_jobs
afj.save_figure = skip_figure
afj.evaluate_example = skip_figure

if __name__ == "__main__":
    afj.main()
