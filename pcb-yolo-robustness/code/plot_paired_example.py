"""Add the noise-augmented column to the paired example (image 0044633) and render it in English.

Run from the project's code folder:  python plot_paired_example.py
Reuses the recorded baseline predictions (failure_analysis/fig2_predictions.csv) and runs only the
three seed-0 noise-aug weights on the conference sigma=20 copy of the example, with the same validator
path, conf>0.25 and IoU>0.45 matching as analyze_failures.py.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parent

import numpy as np

from analyze_failures import (
    EXAMPLE, OUTPUT, Evaluation, case_boxes, collect_predictions, prediction_errors, read_labels,
)
from evaluate_baseline import validator_runtime
from train_nano import EXPERIMENT

MODELS = ("YOLOv8n", "YOLO11n", "YOLO26n")
RUNS_AUG = EXPERIMENT / "benchmark" / "runs_noiseaug"
NEW = OUTPUT / "fig2_noiseaug"
FIGURES = CODE.parent / "figures"


def aug_weight(model: str) -> Path:
    hits = sorted(p for p in (RUNS_AUG / "s0").rglob("best.pt") if model.lower() in str(p).lower())
    if len(hits) != 1:
        raise RuntimeError(f"Expected one seed-0 noise-aug best.pt for {model}, found {hits}")
    return hits[0]


def run_inference() -> list[dict]:
    labels = read_labels(OUTPUT / "fig2_inputs" / "clean" / "labels" / f"{EXAMPLE}.txt")
    data = OUTPUT / "fig2_inputs" / "noise" / "dataset.yaml"
    if not data.exists():
        raise RuntimeError(f"Missing {data}; run analyze_failures.py --figure-only first.")
    model_factory, _ = validator_runtime()
    rows = []
    for model in MODELS:
        weight = aug_weight(model)
        case = Evaluation(model, 0, "noise_aug", weight, data, NEW)
        _, detected = collect_predictions(case, model_factory, example_only=True)
        boxes = detected.get(EXAMPLE, np.empty((0, 6)))
        _, unmatched, wrong = prediction_errors(labels, boxes)
        for box in case_boxes(boxes, unmatched, wrong):
            rows.append({"image": EXAMPLE, "model": model, "seed": 0, "condition": "noise_noiseaug",
                         "weight": str(weight.relative_to(EXPERIMENT)), **box})
        print(f"{model}: {len(boxes)} boxes from {weight}", flush=True)
    NEW.mkdir(parents=True, exist_ok=True)
    fields = ["image", "model", "seed", "condition", "weight", "class", "confidence", "xyxy", "error"]
    with open(NEW / "fig2_noiseaug_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "xyxy": json.dumps(r["xyxy"])})
    return rows


def render() -> None:
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    from PIL import Image

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
    preds = defaultdict(list)
    for path in (OUTPUT / "fig2_predictions.csv", NEW / "fig2_noiseaug_predictions.csv"):
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["seed"] == "0" and float(r["confidence"]) > 0.25:
                    preds[r["model"], r["condition"]].append(r)
    cols = (("clean", "clean", "jpg", "Clean"),
            ("noise", "noise", "jpg", "σ = 20"),
            ("noise_gaussian3", "noise_gaussian3", "png", "σ = 20 + 3×3 filter"),
            ("noise_noiseaug", "noise", "jpg", "σ = 20, noise-aug model"))
    images = {}
    for _, folder, ext, _ in cols:
        with Image.open(OUTPUT / "fig2_inputs" / folder / "images" / f"{EXAMPLE}.{ext}") as im:
            images[folder] = im.convert("RGB")
    cls, x, y, w, h = map(float, (OUTPUT / "fig2_inputs" / "clean" / "labels" / f"{EXAMPLE}.txt").read_text().split())
    gt = (x - w / 2, y - h / 2, x + w / 2, y + h / 2)
    gt_c, cfo_c, other_c = "#ffdc44", "#ff5979", "#67d5ff"

    fig, axes = plt.subplots(3, 4, figsize=(7.0, 5.45))
    fig.subplots_adjust(left=0.08, right=0.995, top=0.94, bottom=0.07, wspace=0.04, hspace=0.05)

    def rect(ax, b, color, ls):
        ax.add_patch(Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, lw=1.1, ls=ls))

    for i, model in enumerate(MODELS):
        for j, (cond, folder, _, title) in enumerate(cols):
            ax = axes[i, j]
            ax.imshow(images[folder], extent=(0, 1, 1, 0), interpolation="nearest")
            ax.set(xlim=(0, 1), ylim=(1, 0), xticks=[], yticks=[])
            if i == 0:
                ax.set_title(title, fontsize=8, pad=3)
            if j == 0:
                ax.set_ylabel(model, fontsize=8.5)
            rect(ax, gt, gt_c, "--")
            dets = preds[model, cond]
            for k, r in enumerate(dets):
                bad_cfo = r["class"] == "CFO" and r["error"]
                color = cfo_c if bad_cfo else other_c
                rect(ax, json.loads(r["xyxy"]), color, ":" if r["error"] and not bad_cfo else "-")
                name = "CFO (FP)" if bad_cfo else (r["class"] + (" (FP)" if r["error"] else ""))
                ax.text(0.03, 0.955 - k * 0.09, f"{name} {float(r['confidence']):.2f}", transform=ax.transAxes,
                        va="top", color=color, fontsize=6.8, bbox={"facecolor": "#171717", "edgecolor": "none", "pad": 0.8})
            if not dets:
                ax.text(0.03, 0.955, "no detection", transform=ax.transAxes, va="top", color="white", fontsize=6.8,
                        bbox={"facecolor": "#171717", "edgecolor": "none", "pad": 0.8})
    handles = [Line2D([], [], color=gt_c, ls="--", lw=1.6, label="SC ground truth"),
               Line2D([], [], color=cfo_c, lw=1.6, label="CFO false positive"),
               Line2D([], [], color=other_c, lw=1.6, label="Other prediction (dotted = unmatched)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5,
               frameon=True, facecolor="#171717", edgecolor="none", framealpha=1,
               labelcolor="white")
    FIGURES.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "eps"):
        fig.savefig(FIGURES / f"fig_paired_example.{ext}", dpi=400, facecolor="white")
    plt.close(fig)
    print("Saved", FIGURES / "fig_paired_example.png")


if __name__ == "__main__":
    if "--render-only" not in sys.argv:
        run_inference()
    render()
