"""Explicit train/test splits and uniform image ranges."""
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device=None):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def make_loader(dataset, batch_size, *, shuffle=False, seed=42, workers=0, device=None):
    rng = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, generator=rng,
                      pin_memory=resolve_device(device).type == "cuda")


def cifar10_loaders(data_dir, batch_size=256, *, seed=42, workers=0, device=None, download=True):
    from torchvision import datasets, transforms

    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    train = datasets.CIFAR10(root=str(Path(data_dir)), train=True, transform=transform, download=download)
    test = datasets.CIFAR10(root=str(Path(data_dir)), train=False, transform=transform, download=download)
    return (make_loader(train, batch_size, shuffle=True, seed=seed, workers=workers, device=device),
            make_loader(test, batch_size, seed=seed, workers=workers, device=device))


def mnist_datasets(data_dir, *, download=True):
    from torchvision import datasets, transforms

    # Consistent with the decoder's Tanh output range.
    transform = transforms.Compose([transforms.Resize((32, 32)), transforms.ToTensor(),
                                    transforms.Normalize((0.5,), (0.5,))])
    return (datasets.MNIST(root=str(Path(data_dir)), train=True, transform=transform, download=download),
            datasets.MNIST(root=str(Path(data_dir)), train=False, transform=transform, download=download))


def normal_class_loader(dataset, digit, batch_size, *, seed=42, workers=0, device=None):
    if not 0 <= digit <= 9:
        raise ValueError("MNIST class must be 0–9.")
    labels = getattr(dataset, "targets", None)
    if labels is None:
        labels = [dataset[i][1] for i in range(len(dataset))]
    indices = torch.as_tensor(labels).eq(digit).nonzero(as_tuple=True)[0].tolist()
    if not indices:
        raise ValueError(f"No training examples for digit {digit}.")
    return make_loader(Subset(dataset, indices), batch_size, shuffle=True, seed=seed,
                       workers=workers, device=device)
