"""Generate new visual summaries of the archived CSVs, not new experiments."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_rows(path):
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def plot_historical(results="results"):
    root = Path(results)
    out = root / "figures"
    out.mkdir(exist_ok=True)
    metrics = read_rows(root / "metrics.csv")
    labels = {"dcgan_baseline_100ep": "Baseline · 100 epochs",
              "dcgan_reference_60ep": "Reference · 60 epochs",
              "dcgan_noise_64": "Noise dim 64", "dcgan_noise_150": "Noise dim 150",
              "dcgan_no_batchnorm": "No batch norm", "dcgan_smoothing_08": "Label 0.8",
              "dcgan_smoothing_09": "Label 0.9", "dcgan_leakyrelu_tanh": "LeakyReLU / Tanh",
              "dcgan_relu_relu": "ReLU / ReLU"}
    data = [r for r in metrics if r["run_id"] in labels]
    names = [labels[r["run_id"]] for r in data]
    vals = [float(r["fid"]) for r in data]
    ranks = np.arange(len(data))
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharey=True)
    palette = ["#4c566a", "#147d83"] + ["#678ea5"]*(len(data)-2)
    axes[0].barh(ranks, vals, color=palette)
    axes[0].set(yticks=ranks, yticklabels=names, xlabel="FID (lower is better)")
    axes[0].invert_yaxis()
    axes[1].barh(ranks, [float(r["inception_score"]) for r in data], color=palette)
    axes[1].set(xlabel="Inception Score (higher is better)")
    for ax in axes:
        ax.grid(axis="x", alpha=.2)
        ax.set_axisbelow(True)
        for bars in ax.containers:
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_xlim(0, ax.get_xlim()[1]*1.12)
    fig.suptitle("Archived DCGAN experiments")
    fig.text(.5, .018, "100-epoch baseline is not a controlled 60-epoch comparison; historical training used both CIFAR-10 splits.",
             ha="center", fontsize=9)
    fig.subplots_adjust(left=.22, bottom=.12, right=.97, top=.88, wspace=.12)
    fig.savefig(out / "historical_dcgan_metrics.png", dpi=160)
    plt.close(fig)

    scores = read_rows(root / "anomaly_detection.csv")
    x = [int(r["normal_class"]) for r in scores]
    auc = [float(r["auc_roc"]) for r in scores]
    fig, ax = plt.subplots(figsize=(8, 4.7))
    bars = ax.bar(x, auc, color="#147d83")
    ax.axhline(.5, color="#78818d", linestyle="--", label="Chance AUC")
    ax.set(title="Archived GANomaly-inspired MNIST results", xlabel="Normal digit",
           ylabel="AUC-ROC", xticks=x, ylim=(0, 1.08))
    ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out / "historical_anomaly_auc.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot_historical()
