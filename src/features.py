"""t-SNE of real and generated ResNet-18 features."""
import inspect
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn.functional import interpolate

from .data import resolve_device
from .evaluation import generated_batches, real_batches
from .reporting import write_rows


def feature_input(images):
    images = ((images + 1) / 2).clamp(0, 1)
    images = interpolate(images, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    mean = images.new_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
    return (images - mean) / std


def tsne_features(generator, cfg, real_loader, out_dir, *, samples=500, batch_size=64, device=None):
    from torchvision.models import resnet18, ResNet18_Weights
    from sklearn.manifold import TSNE

    if samples < 2:
        raise ValueError("At least two samples per group are required.")
    device = resolve_device(device)
    backbone = resnet18(weights=ResNet18_Weights.DEFAULT).to(device).eval()
    backbone.fc = torch.nn.Identity()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)

    def collect(batches):
        with torch.no_grad():
            return np.concatenate([backbone(feature_input(batch.to(device))).cpu().numpy()
                                   for batch in batches], axis=0)

    real = collect(real_batches(real_loader, samples))
    fake = collect(generated_batches(generator, cfg, samples, batch_size, device=device))
    args = dict(n_components=2, perplexity=min(30, 2*samples-1), random_state=cfg.seed,
                init="pca", learning_rate="auto")
    args["max_iter" if "max_iter" in inspect.signature(TSNE).parameters else "n_iter"] = 1000
    points = TSNE(**args).fit_transform(np.concatenate([real, fake], axis=0))
    labels = ["real"] * samples + ["generated"] * samples
    rows = [dict(x=float(x), y=float(y), group=group) for (x, y), group in zip(points, labels)]
    write_rows(out / "tsne.csv", rows)
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(*points[:samples].T, label="Real (test)", s=12, alpha=.5)
    ax.scatter(*points[samples:].T, label="Generated", s=12, alpha=.5)
    ax.set(title="t-SNE of ResNet-18 features", xlabel="Dimension 1", ylabel="Dimension 2")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "tsne.png", dpi=160)
    plt.close(fig)
    return rows
