# Robustness of lightweight YOLO detectors for PCB inspection

Code for the manuscript *"Severity-Dependent Robustness and Failure Modes of Lightweight YOLO Detectors for Printed Circuit Board Inspection"*.

It trains YOLOv8n, YOLO11n and YOLO26n (and their L variants) on DsPCBSD+, evaluates them under graded Gaussian noise, motion blur and illumination changes, analyses the failures, and compares a 3×3 Gaussian inference filter with training-time noise augmentation.

## Contents

- `code/`: data preparation, training, evaluation, failure analysis, timing and figure scripts
- `results/`: summary CSV files behind the reported tables and figures

The dataset, trained weights and corrupted images are not included. The scripts regenerate the corrupted images from fixed seeds.

## Check the figures without a GPU

```
pip install -r requirements.txt
python code/make_figures.py
```

This draws Figs. 2–5 from `results/` into `figures/`. Fig. 1 also needs the images from step 1 below.

## Full reproduction

**Environment.** The paper used Python 3.13, PyTorch 2.12.0, Ultralytics 8.4.3 and an NVIDIA GeForce RTX 5070. Training and evaluation need a CUDA GPU. Install a CUDA build of PyTorch, then `pip install -r requirements.txt`.

**Dataset.** Download DsPCBSD+ from <https://doi.org/10.6084/m9.figshare.24970329>. Put its `Data_YOLO` folder at `data/Data_YOLO`, or set the environment variable `DSPCBSD_DATASET` to its path. It must contain `images/train`, `images/val`, `labels/train` and `labels/val`.

**Pretrained weights.** Run from the repository root:

```
python -c "from ultralytics.utils.downloads import attempt_download_asset as d; [d(f'experiment/{m}.pt') for m in ('yolov8n','yolo11n','yolo26n','yolov8l','yolo11l','yolo26l')]"
```

**Run the scripts in this order.** Later steps reuse records from earlier ones.

| Step | Command (`python code/...`) | Purpose |
|---|---|---|
| 1 | `run_yolo8_11_26.py` | Conference conditions and the single-seed conference runs |
| 2 | `prepare_graded_noise.py` | Graded noise sets, realization r0 |
| 3 | `prepare_severity.py` | Graded blur and illumination sets; checks all sets |
| 4 | `train_nano.py` | Nano baselines, seeds 0–2 |
| 5 | `train_large.py` | L models, seeds 0–2 |
| 6 | `train_noiseaug.py` | Noise-augmented nano models, seeds 0–2 |
| 7 | `evaluate_baseline.py` | Conference conditions, three seeds |
| 8 | `evaluate_severity.py` | Severity curves and 90% retention intervals |
| 9 | `evaluate_noise_replicates.py` | Noise realizations r1 and r2 |
| 10 | `compare_filters.py` | Preliminary screening of six filters |
| 11 | `evaluate_denoise.py` | 3×3 Gaussian filter |
| 12 | `evaluate_noiseaug.py` | Noise augmentation, with and without the filter |
| 13 | `evaluate_noiseaug_sideeffects.py` | Augmented models under blur and illumination |
| 14 | `benchmark_efficiency.py --match-validation` | Latency and complexity at 352×352 |
| 15 | `evaluate_scale.py` | Nano vs. L models |
| 16 | `evaluate_noise_replicates_scale.py` | Nano vs. L across noise realizations |
| 17 | `analyze_failures.py` | Recall by box size, per-class AP, CFO errors |
| 18 | `analyze_noiseaug_failures.py` | The same analysis for the augmented models |
| 19 | `analyze_failures.py --figure-only`, then `plot_paired_example.py` | Fig. 6 |
| 20 | `make_figures.py --results experiment/benchmark` | Figs. 1–5 from your own run |

To create the conference conditions without repeating the conference training, replace step 1 with `prepare_robustness.py --dataset <Data_YOLO> --output experiment/robust_sets`. Step 10 then needs `--runs experiment/benchmark/runs/s0`.

## Notes

- **Two noise pipelines.** The conference σ=20 set (`prepare_robustness.py`) clips and then truncates to 8 bits. The graded sets and the training augmentation round before clipping. The conference set is kept unchanged so that results stay comparable.
- **Input size.** With `imgsz=320`, the Ultralytics validator pads each side by 16 px, so the network input is 352×352.
- **Variation between runs.** Latency depends on the hardware, and retrained mAP can differ slightly between GPUs and library versions.

## Licence

The code is released under AGPL-3.0 (see `LICENSE`), because it builds on [Ultralytics](https://github.com/ultralytics/ultralytics), which uses the same licence. DsPCBSD+ has its own licence; please cite its authors when using it.
