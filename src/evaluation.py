"""FID / Inception Score evaluation and exact-count generated batches."""
import torch

from .data import resolve_device
from .training import sample_noise, sample_labels


def to_uint8(images):
    """Convert [-1, 1] model/dataset tensors to Inception's [0, 255] RGB."""
    return ((images.detach().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def generated_batches(generator, cfg, count, batch_size, *, device=None):
    if count < 1 or batch_size < 1:
        raise ValueError("count and batch_size must be positive.")
    device = resolve_device(device)
    was_training = generator.training
    generator.eval()
    try:
        with torch.no_grad():
            remaining = count
            while remaining:
                n = min(batch_size, remaining)
                yield generator(sample_noise(cfg, n, device), sample_labels(cfg, n, device))
                remaining -= n
    finally:
        generator.train(was_training)


def real_batches(loader, count):
    if count < 1:
        raise ValueError("count must be positive.")
    remaining = count
    for images, _ in loader:
        batch = images[:remaining]
        yield batch
        remaining -= len(batch)
        if not remaining:
            return
    raise ValueError(f"Dataset has fewer than {count} available examples.")


def calculate_fid_is(generator, cfg, real_loader, *, samples=5000, batch_size=32, device=None):
    """Evaluate equal-size samples using held-out CIFAR-10 data, not training data."""
    if samples < 2:
        raise ValueError("At least two samples are required.")
    try:
        from torchmetrics.image.inception import InceptionScore
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError as exc:
        raise RuntimeError("Install torchmetrics and torch-fidelity from requirements.txt.") from exc
    device = resolve_device(device)
    inception = InceptionScore(splits=min(10, samples)).to(device)
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    for batch in generated_batches(generator, cfg, samples, batch_size, device=device):
        pixels = to_uint8(batch).to(device)
        inception.update(pixels)
        fid.update(pixels, real=False)
    for batch in real_batches(real_loader, samples):
        fid.update(to_uint8(batch).to(device), real=True)
    mean, std = inception.compute()
    return dict(inception_score=float(mean), inception_std=float(std),
                fid=float(fid.compute()), real_samples=samples, generated_samples=samples,
                real_split="CIFAR-10 test")
