"""Render Figs. 1-5 of the paper from the recorded summary CSVs (no GPU needed).

Usage: python code/make_figures.py [--results results] [--out figures]
Use --results experiment/benchmark to plot your own re-run. Fig. 1 also needs the images in
experiment/robust_sets and is skipped without them. Fig. 6 is rendered by plot_paired_example.py.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--results", type=Path, default=ROOT / "results")
parser.add_argument("--out", type=Path, default=ROOT / "figures")
args = parser.parse_args()
DATA, OUT = args.results, args.out
MODELS = ("YOLOv8n", "YOLO11n", "YOLO26n")
COLORS = ("#17639b", "#b65019", "#22805d")
MARKERS = ("o", "s", "^")
SMALL = {"font.size": 7}
plt.rcParams.update({"font.size": 8, "axes.spines.right": False, "axes.spines.top": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "axes.grid": True, "grid.color": "#e2e2e2",
                     "grid.linewidth": 0.5, "axes.axisbelow": True})


def table(p):
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def save(fig, stem):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("Saved", OUT / f"{stem}.pdf")


def examples():
    """Fig. 1: one validation crop under the four conference conditions."""
    sets = ROOT / "experiment" / "robust_sets"
    stem = "0044633"
    if not (sets / "clean" / "images" / f"{stem}.jpg").is_file():
        print("Fig. 1 skipped: run prepare_robustness.py first.")
        return
    _, x, y, w, h = map(float, (sets / "clean" / "labels" / f"{stem}.txt").read_text().split()[:5])
    panels = (("clean", "Clean"), ("noise", "Gaussian noise σ=20"), ("illumination", "Illumination ×1.45"),
              ("blur", "Motion blur k=9 px"))
    fig, axes = plt.subplots(1, 4, figsize=(3.4, 1.0))
    for ax, (name, title) in zip(axes, panels):
        ax.imshow(plt.imread(sets / name / "images" / f"{stem}.jpg"), extent=(0, 1, 1, 0))
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, fill=False, edgecolor="#ffd43b", lw=0.8))
        ax.set_title(title, fontsize=5.8, pad=2)
        ax.axis("off")
    fig.subplots_adjust(wspace=0.04, left=0, right=1, bottom=0, top=1)
    save(fig, "fig_examples")


# Interval in which the mean retention of the three models first falls below 90% (Table IV).
THRESH = {"noise": [(5, 10)], "blur": [(5, 7)], "illumination": [(1.45, 1.60)]}


def severity_map():
    """Fig. 2: absolute mAP50-95 vs. severity (3-seed mean, error bar = sample SD), threshold interval shaded."""
    rows = table(DATA / "eval_severity" / "severity_summary.csv")
    panels = (("noise", "(a) Gaussian noise", r"Noise std. $\sigma$"),
              ("blur", "(b) Horizontal motion blur", "Kernel length $k$ (px)"),
              ("illumination", "(c) Illumination gain", r"Gain $\alpha$"))
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(7.0, 2.4))
    for ax, (dist, title, xl) in zip(axes, panels):
        clean = []
        for m, c, mk in zip(MODELS, COLORS, MARKERS):
            g = sorted((r for r in rows if r["disturbance"] == dist and r["model"] == m), key=lambda r: float(r["level"]))
            x = [float(r["level"]) for r in g]
            clean += [float(r["map50_95_mean"]) for r in g if r["condition"] == "clean"]
            ax.errorbar(x, [float(r["map50_95_mean"]) for r in g], yerr=[float(r["map50_95_sd"]) for r in g],
                        color=c, marker=mk, ms=3, lw=1, capsize=1.6, elinewidth=0.6, label=m, zorder=3)
        for a, b in THRESH[dist]:
            ax.axvspan(a, b, color="#fbefc9", lw=0, zorder=0)
            ax.text((a + b) / 2, 0.585, "<90%", ha="center", va="top", fontsize=6.5, color="#8a6d00")
        ref = 0.9 * np.mean(clean)
        ax.axhline(ref, color="#555", lw=0.7, ls="--", zorder=1)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel(xl)
        lab = lambda v: f"{v:.2f}" if dist == "illumination" else f"{v:g}"
        cl = {"noise": 0, "blur": 1, "illumination": 1.0}[dist]
        if dist == "illumination":
            ax.set_xticks(x, [lab(v) + (" (Clean)" if v == cl else "") for v in x], rotation=40, ha="right",
                          rotation_mode="anchor", fontsize=7)
        else:
            ax.set_xticks(x, [lab(v) + ("\n(Clean)" if v == cl else "") for v in x], fontsize=7)
    axes[2].text(0.42, ref - 0.012, "90% of Clean\n(3-model mean)", ha="left", va="top", fontsize=6.3, color="#555")
    axes[0].text(25, 0.44, "YOLO26n: 89.1% of Clean\nalready at σ=5", ha="right", va="top", fontsize=6.3, color=COLORS[2])
    axes[0].set_ylabel("mAP50–95")
    axes[0].set_ylim(0, 0.59)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08))
    save(fig, "fig_severity_map")


def mean_over_models(rows, value):
    return float(np.mean([value(next(r for r in rows if r["model"] == m)) for m in MODELS]))


def size_recall_values():
    conditions = ("clean", "noise_s05", "noise_s10", "noise_s15", "noise", "noise_s25")
    curves = {}
    for size in ("small", "medium", "large"):
        curves[size] = []
        for source in ("failure_analysis", "failure_analysis_noiseaug"):
            rows = [r for r in table(DATA / source / "size_recall_summary.csv") if r["class"] == "ALL" and r["size"] == size]
            curves[size].append([
                mean_over_models([r for r in rows if r["condition"] == c], lambda r: 100 * float(r["recall_mean"]))
                for c in conditions
            ])
    return curves


def cfo_values():
    """Mean unmatched CFO count per image and mean of the per-model shares covering at least half the image."""
    conditions = ("clean", "noise_s05", "noise_s10", "noise_s15", "noise", "noise_s25", "noise_gaussian3")
    result = []
    for source in ("failure_analysis", "failure_analysis_noiseaug"):
        rows = table(DATA / source / "cfo_errors_summary.csv")
        groups = [[r for r in rows if r["condition"] == c] for c in conditions]
        result.append([mean_over_models(g, lambda r: float(r["cfo_unmatched_per_image_mean"])) for g in groups])
        result.append([
            mean_over_models(g, lambda r: 100 * float(r["cfo_unmatched_area_ge_half_mean"]) / float(r["cfo_unmatched_mean"]))
            for g in groups
        ])
    return result


@plt.rc_context(SMALL)
def size_recall():
    """Fig. 3: recall by box size, mean over three models and three seeds."""
    curves = size_recall_values()
    xs = [0, 5, 10, 15, 20, 25]
    fig, ax = plt.subplots(figsize=(3.3, 1.9))
    for (b, a, lab, col, mk) in ((*curves["small"], "Small (≤Q25)", "#c0392b", "o"),
                                 (*curves["medium"], "Medium", "#7f8c8d", "s"),
                                 (*curves["large"], "Large (>Q75)", "#2c3e50", "^")):
        ax.plot(xs, b, color=col, marker=mk, ms=3.2, lw=1.1, label=f"{lab}, baseline")
        ax.plot(xs, a, color=col, marker=mk, ms=3.2, lw=1.1, ls="--", mfc="white", label=f"{lab}, noise-aug")
    ax.set_xticks(xs, ["0", "5", "10", "15", "20*", "25"])
    ax.set_xlabel("Gaussian noise σ (0 = Clean)")
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 100)
    h = []
    for c, m, l in (("#c0392b", "o", "Small"), ("#7f8c8d", "s", "Medium"), ("#2c3e50", "^", "Large")):
        h.append(Line2D([], [], color=c, marker=m, ms=3.2, lw=1.1, label=f"{l}, baseline"))
        h.append(Line2D([], [], color=c, marker=m, ms=3.2, lw=1.1, ls="--", mfc="white", label=f"{l}, noise-aug"))
    ax.legend(handles=h, frameon=False, fontsize=5.8, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=2.4)
    save(fig, "fig_size_recall")


@plt.rc_context(SMALL)
def cfo_errors():
    """Fig. 4: unmatched CFO predictions."""
    cnt_b, shr_b, cnt_a, shr_a = cfo_values()
    conds = ["0", "5", "10", "15", "20*", "25", "F"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.4, 1.95))
    x = np.arange(len(conds)); w = 0.38
    for ax, b, a, title, yl in ((a1, cnt_b, cnt_a, "(a) Unmatched CFO / image", "Count per image"),
                                (a2, shr_b, shr_a, "(b) Share covering ≥50% of image", "Share (%)")):
        ax.bar(x - w / 2, b, w, color="#9e9e9e", label="Baseline")
        ax.bar(x + w / 2, a, w, color="#2b7bba", label="Noise-aug")
        ax.set_xticks(x, conds, fontsize=6)
        ax.set_title(title, fontsize=7, pad=3)
        ax.set_ylabel(yl, fontsize=6.5)
        ax.tick_params(axis="y", labelsize=6)
    a1.legend(frameon=False, fontsize=6.3, ncol=2, loc="lower center", bbox_to_anchor=(1.12, 1.12))
    fig.subplots_adjust(left=0.1, right=0.995, wspace=0.28, bottom=0.2, top=0.8)
    fig.text(0.55, 0.02, "Gaussian noise σ (0 = Clean; F = σ=20* + 3×3 filter)", ha="center", fontsize=6.3)
    save(fig, "fig_cfo_errors")


def mitigation():
    """Fig. 5: filter vs. noise augmentation."""
    s = {r["model"]: r for r in table(DATA / "eval_noiseaug" / "denoise_comparison_summary.csv")}
    acc = table(DATA / "eval_noiseaug" / "accuracy_summary.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.15, 1]})
    cfgs = (("base_noise", "Baseline", "#bdbdbd", None), ("base_noise_gaussian3", "Baseline + 3×3 filter", "#8c8c8c", None),
            ("aug_noise", "Noise-aug", "#2b7bba", None), ("aug_noise_gaussian3", "Noise-aug + 3×3 filter", "#2b7bba", "///"))
    x = np.arange(3); w = 0.2
    for j, (k, lab, c, hatch) in enumerate(cfgs):
        a.bar(x + (j - 1.5) * w, [float(s[m][f"{k}_map50_95_mean"]) for m in MODELS], w,
              yerr=[float(s[m][f"{k}_map50_95_sd"]) for m in MODELS], color=c, hatch=hatch, edgecolor="white" if not hatch else "#0d3c61",
              lw=0.4, label=lab, error_kw={"lw": 0.6, "capsize": 1.5})
    for i, m in enumerate(MODELS):
        a.hlines(float(s[m]["base_clean_map50_95_mean"]), i - 0.45, i + 0.45, colors="k", linestyles="--", lw=0.8,
                 label="Baseline Clean" if i == 0 else None)
        rec = float(s[m]["training_noiseaug_loss_recovery_percent_mean"])
        a.text(i + 0.5 * w, float(s[m]["aug_noise_map50_95_mean"]) - 0.05, f"{rec:.0f}%\nrecov.", ha="center", va="top", fontsize=6, color="white", rotation=90)
    a.set_xticks(x, MODELS)
    a.set_ylim(0, 0.62)
    a.set_ylabel("mAP50–95 on σ=20*")
    a.set_title("(a) Strong noise (σ=20*): four configurations", fontsize=8.5)
    a.legend(frameon=False, fontsize=6.3, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))

    levels = (("clean", 0), ("noise_s05", 5), ("noise_s10", 10), ("noise", 20))
    xs = [lv for _, lv in levels]
    h = []
    for m, c, mk in zip(MODELS, COLORS, MARKERS):
        rr = [next(r for r in acc if r["model"] == m and r["condition"] == cd) for cd, _ in levels]
        b.errorbar(xs, [float(r["retention_percent_baseline_mean"]) for r in rr], yerr=[float(r["retention_percent_baseline_sd"]) for r in rr],
                   color=c, marker=mk, ms=3.2, lw=1.1, capsize=1.5, elinewidth=0.6)
        b.errorbar(xs, [float(r["retention_percent_noiseaug_mean"]) for r in rr], yerr=[float(r["retention_percent_noiseaug_sd"]) for r in rr],
                   color=c, marker=mk, ms=3.2, lw=1.1, ls="--", mfc="white", capsize=1.5, elinewidth=0.6)
        h.append(Line2D([], [], color=c, marker=mk, ms=3.2, lw=1.1, label=f"{m}, baseline"))
        h.append(Line2D([], [], color=c, marker=mk, ms=3.2, lw=1.1, ls="--", mfc="white", label=f"{m}, noise-aug"))
    b.axhline(90, color="#555", lw=0.7, ls=":")
    b.set_xticks(xs, ["Clean", "5", "10", "20*"])
    b.set_xlabel("Gaussian noise σ")
    b.set_ylabel("Retention (% of own Clean)")
    b.set_ylim(0, 105)
    b.set_title("(b) Retention vs. noise level", fontsize=8.5)
    b.legend(handles=h, frameon=False, fontsize=6.0, ncol=1, loc="lower left", handlelength=2.4)
    fig.tight_layout()
    save(fig, "fig_mitigation")


if __name__ == "__main__":
    examples()
    severity_map()
    size_recall()
    cfo_errors()
    mitigation()
