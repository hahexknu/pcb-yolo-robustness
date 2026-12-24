"""Evaluate the nine nano checkpoints on the four Table I conditions."""

from __future__ import annotations

import argparse
import csv
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev

from train_nano import BATCH, DEVICE, EXPERIMENT, IMAGE_SIZE, SEEDS, WORKERS, is_complete


RUNS = EXPERIMENT / "benchmark" / "runs"
OUTPUT = EXPERIMENT / "benchmark" / "eval_table_i"
MODELS = {"YOLOv8n": "yolov8n", "YOLO11n": "yolo11n", "YOLO26n": "yolo26n"}
CONDITIONS = ("clean", "noise", "illumination", "blur")
CLASSES = ("SH", "SP", "SC", "OP", "MB", "HB", "CS", "CFO", "BMFO")
VAL_ARGS = {
    "split": "val",
    "imgsz": IMAGE_SIZE,
    "batch": BATCH,
    "device": DEVICE,
    "workers": WORKERS,
    "half": False,
    "conf": 0.001,
    "iou": 0.7,
    "max_det": 300,
    "plots": True,
    "verbose": False,
}


@dataclass(frozen=True)
class Evaluation:
    model: str
    seed: int
    condition: str
    weight: Path
    data: Path
    output: Path = OUTPUT

    @property
    def tag(self) -> str:
        return f"{self.model}_s{self.seed}_{self.condition}"

    @property
    def record_path(self) -> Path:
        return self.output / "records" / f"{self.tag}.json"


def build_jobs(
    datasets: dict[str, Path] | None = None,
    output: Path = OUTPUT,
    *,
    runs: Path = RUNS,
    models: dict[str, str] = MODELS,
) -> list[Evaluation]:
    if datasets is None:
        datasets = {name: EXPERIMENT / "robust_sets" / name / "dataset.yaml" for name in CONDITIONS}
    for path in datasets.values():
        if not path.is_file():
            raise FileNotFoundError(path)

    jobs = []
    for seed in SEEDS:
        for model, stem in models.items():
            run = runs / f"s{seed}" / stem
            if not is_complete(run):
                raise RuntimeError(f"Expected completed training with best.pt: {run}")
            for condition, data in datasets.items():
                jobs.append(Evaluation(model, seed, condition, run / "weights" / "best.pt", data, output))
    return jobs


@contextmanager
def atomic_text(destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as file:
            yield file
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    with atomic_text(path) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def file_identity(path: Path) -> dict:
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "modified_ns": stat.st_mtime_ns}


def read_record(job: Evaluation, runtime: dict, output: Path | None = None) -> dict | None:
    path = job.record_path if output is None else output / "records" / job.record_path.name
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    inputs = {"weight": file_identity(job.weight), "data_yaml": file_identity(job.data)}
    if record["inputs"] == inputs and record["runtime"] == runtime and record["validator"] == VAL_ARGS:
        return record
    return None


def evaluate(job: Evaluation, model_factory, runtime: dict) -> dict:
    metrics = model_factory(str(job.weight)).val(
        data=str(job.data), project=str(job.output / "plots"), name=job.tag, exist_ok=True, **VAL_ARGS
    )
    indices = [int(index) for index in metrics.box.ap_class_index]
    if tuple(metrics.names[i] for i in range(len(metrics.names))) != CLASSES or set(indices) != set(range(len(CLASSES))):
        raise RuntimeError(f"Expected all nine DsPCBSD+ classes for {job.tag}.")
    if int(metrics.nt_per_class.sum()) != 4092:
        raise RuntimeError(f"Expected 4,092 labeled defects for {job.tag}.")

    matrix = metrics.confusion_matrix.matrix
    if matrix.shape != (len(CLASSES) + 1, len(CLASSES) + 1):
        raise RuntimeError(f"Unexpected confusion matrix dimensions for {job.tag}.")

    key = {"model": job.model, "seed": job.seed, "condition": job.condition}
    overall = {
        **key,
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "ms_preprocess": metrics.speed["preprocess"],
        "ms_inference": metrics.speed["inference"],
        "ms_postprocess": metrics.speed["postprocess"],
        "weights": str(job.weight),
        "data_yaml": str(job.data),
    }
    per_class = []
    for i, class_id in enumerate(indices):
        precision, recall, ap50, ap = metrics.box.class_result(i)
        per_class.append({
            **key,
            "class_id": class_id,
            "class": CLASSES[class_id],
            "instances": int(metrics.nt_per_class[class_id]),
            "precision": float(precision),
            "recall": float(recall),
            "ap50": float(ap50),
            "ap50_95": float(ap),
            "background_fp": int(matrix[class_id, -1]),
        })

    return {
        "inputs": {"weight": file_identity(job.weight), "data_yaml": file_identity(job.data)},
        "runtime": runtime,
        "validator": VAL_ARGS,
        "overall": overall,
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def table_rows(index: dict) -> list[dict]:
    table = []
    for model in MODELS:
        row = {"model": model, "n_seeds": len(SEEDS)}
        seed_retentions = {seed: [] for seed in SEEDS}
        for condition in CONDITIONS:
            results = [index[model, seed, condition] for seed in SEEDS]
            maps = [r["map50_95"] for r in results]
            row[f"{condition}_map50_95_mean"] = mean(maps)
            row[f"{condition}_map50_95_sd"] = stdev(maps)
            if condition == "clean":
                continue
            retentions = [r["retention_percent"] for r in results]
            for seed, retention in zip(SEEDS, retentions, strict=True):
                seed_retentions[seed].append(retention)
            row[f"{condition}_retention_percent_mean"] = mean(retentions)
            row[f"{condition}_retention_percent_sd"] = stdev(retentions)
        per_seed_means = [mean(values) for values in seed_retentions.values()]
        row["mean_retention_percent_mean"] = mean(per_seed_means)
        row["mean_retention_percent_sd"] = stdev(per_seed_means)
        table.append(row)
    return table


def export_metrics(records: list[dict], output: Path) -> dict:
    rows = [record["overall"].copy() for record in records]
    index = {(r["model"], r["seed"], r["condition"]): r for r in rows}
    for row in rows:
        clean = index.get((row["model"], row["seed"], "clean"))
        if clean is None:
            row["retention_percent"] = ""
            continue
        clean_map = clean["map50_95"]
        if clean_map <= 0:
            raise RuntimeError(f"Cannot calculate retention with zero Clean mAP: {row['model']} seed {row['seed']}.")
        row["retention_percent"] = 100 * row["map50_95"] / clean_map

    write_csv(output / "metrics.csv", rows)
    write_csv(output / "per_class.csv", [r for record in records for r in record["per_class"]])
    return index


def validator_runtime():
    os.environ.setdefault("YOLO_CONFIG_DIR", str(EXPERIMENT / "ultralytics_config"))
    import torch
    import ultralytics

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Install a CUDA build of PyTorch and check the GPU driver.")
    return ultralytics.YOLO, {
        "ultralytics": ultralytics.__version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(DEVICE),
    }


@contextmanager
def evaluation_lock(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".evaluation.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another evaluation is already running in {output}.") from error
        yield


def run_jobs(jobs: list[Evaluation], model_factory, runtime: dict, reuse_output: Path | None = None) -> None:
    for i, job in enumerate(jobs, 1):
        record = read_record(job, runtime)
        status = "reused"
        if record is None:
            previous = read_record(job, runtime, reuse_output) if reuse_output is not None else None
            if previous is None:
                record = evaluate(job, model_factory, runtime)
                status = "evaluated"
            else:
                record = previous
                status = f"reused from {reuse_output.name}"
            with atomic_text(job.record_path) as file:
                json.dump(record, file, indent=2, allow_nan=False)
        print(f"[{i}/{len(jobs)}] {job.tag}: {status}, mAP50-95={record['overall']['map50_95']:.5f}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true", help="Evaluate only YOLOv8n seed 0 on Clean.")
    args = parser.parse_args()
    jobs = build_jobs()
    model_factory, runtime = validator_runtime()
    with evaluation_lock(OUTPUT):
        run_jobs(jobs[:1] if args.smoke_test else jobs, model_factory, runtime)
        records = [record for job in jobs if (record := read_record(job, runtime)) is not None]
        index = export_metrics(records, OUTPUT)
        if len(records) == len(jobs):
            write_csv(OUTPUT / "table_i.csv", table_rows(index))
        print(f"Saved {len(records)}/{len(jobs)} Table I evaluations under {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
