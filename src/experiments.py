"""Command-line and notebook-friendly experiment entry points."""
import argparse
from dataclasses import replace
from pathlib import Path

from .config import PRESETS, SWEEP_NAMES, AnomalyConfig
from .data import cifar10_loaders, mnist_datasets, set_seed, resolve_device
from .training import load_generator, train_gan
from .evaluation import calculate_fid_is
from .reporting import write_json


def run_preset(name, *, data_dir="data", runs_dir="results/runs", epochs=None,
               batch_size=None, seed=42, workers=0, device=None, evaluate=False, samples=5000,
               run_name=None):
    cfg = PRESETS[name]
    updates = dict(seed=seed)
    if epochs is not None:
        updates["epochs"] = epochs
    if batch_size is not None:
        updates["batch_size"] = batch_size
    cfg = replace(cfg, **updates)
    device = resolve_device(device)
    set_seed(seed)
    train, test = cifar10_loaders(data_dir, cfg.batch_size, seed=seed, workers=workers, device=device)
    path = Path(runs_dir) / (run_name or name)
    g, _, history = train_gan(cfg, train, path, device=device)
    if evaluate:
        metrics = calculate_fid_is(g, cfg, test, samples=samples, device=device)
        write_json(path / "evaluation.json", metrics)
        print(metrics)
    return history


def evaluate_checkpoint(checkpoint, *, data_dir="data", output=None, samples=5000, batch_size=32,
                        workers=0, device=None):
    device = resolve_device(device)
    g, cfg = load_generator(checkpoint, device=device)
    set_seed(cfg.seed)
    _, test = cifar10_loaders(data_dir, batch_size, seed=cfg.seed, workers=workers, device=device)
    metrics = calculate_fid_is(g, cfg, test, samples=samples, batch_size=batch_size, device=device)
    target = Path(output) if output else Path(checkpoint).parent / "evaluation.json"
    if target.exists():
        raise FileExistsError(f"Refusing to overwrite {target}")
    write_json(target, metrics)
    return metrics


def visualize_checkpoint(checkpoint, *, data_dir="data", output=None, samples=500, workers=0, device=None):
    from .features import tsne_features

    device = resolve_device(device)
    g, cfg = load_generator(checkpoint, device=device)
    set_seed(cfg.seed)
    _, test = cifar10_loaders(data_dir, 64, seed=cfg.seed, workers=workers, device=device)
    return tsne_features(g, cfg, test, output or Path(checkpoint).parent / "tsne",
                         samples=samples, device=device)


def run_mnist(*, data_dir="data", output="results/runs/ganomaly", digits=range(10),
              epochs=35, batch_size=64, seed=42, workers=0, device=None):
    from .anomaly import run_anomaly

    cfg = AnomalyConfig(epochs=epochs, batch_size=batch_size, seed=seed)
    train, test = mnist_datasets(data_dir)
    return run_anomaly(cfg, train, test, output, digits=digits, workers=workers, device=device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    def common(p, batch_size=None):
        p.add_argument("--data-dir", default="data")
        p.add_argument("--device", default=None, help="cpu, cuda or automatic")
        p.add_argument("--workers", type=int, default=0)
        if batch_size is not None:
            p.add_argument("--batch-size", type=int, default=batch_size)

    p = commands.add_parser("train")
    common(p)
    p.add_argument("--preset", choices=PRESETS, default="dcgan_baseline_100ep")
    p.add_argument("--runs-dir", default="results/runs")
    p.add_argument("--run-name")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--samples", type=int, default=5000)

    p = commands.add_parser("evaluate")
    common(p, 32)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--samples", type=int, default=5000)
    p.add_argument("--output")

    p = commands.add_parser("tsne")
    common(p)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--samples", type=int, default=500)
    p.add_argument("--output")

    p = commands.add_parser("anomaly")
    common(p, 64)
    p.add_argument("--output", default="results/runs/ganomaly")
    p.add_argument("--digits", type=int, choices=range(10), nargs="+", default=list(range(10)))
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--seed", type=int, default=42)
    args = vars(parser.parse_args())
    command = args.pop("command")
    if command == "train":
        run_preset(args.pop("preset"), **args)
    elif command == "evaluate":
        print(evaluate_checkpoint(**args))
    elif command == "tsne":
        visualize_checkpoint(**args)
    else:
        print(run_mnist(**args))


if __name__ == "__main__":
    main()
