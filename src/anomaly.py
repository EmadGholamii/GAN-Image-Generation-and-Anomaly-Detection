"""GANomaly-inspired MNIST anomaly training using the exercise's shared encoder."""
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
import matplotlib.pyplot as plt

from .data import set_seed, resolve_device, make_loader, normal_class_loader
from .models import make_anomaly_models
from .reporting import new_run_directory, write_json, write_rows
from .training import frozen


def generator_losses(g, d, x, cfg):
    reconstructed, z, z_hat = g(x)
    # D remains differentiable with respect to the generated images but is frozen.
    with torch.no_grad():
        _, features_real = d(x, return_features=True)
    _, features_fake = d(reconstructed, return_features=True)
    adv = F.mse_loss(features_fake, features_real)
    con = F.l1_loss(reconstructed, x)
    enc = F.mse_loss(z_hat, z)
    total = cfg.weight_adv * adv + cfg.weight_con * con + cfg.weight_enc * enc
    return total, adv, con, enc


def anomaly_step(g, d, opt_g, opt_d, x, cfg):
    opt_d.zero_grad(set_to_none=True)
    with torch.no_grad():
        reconstructed, _, _ = g(x)
    real, fake = d(x), d(reconstructed)
    d_loss = F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(fake, torch.zeros_like(fake))
    d_loss.backward()
    opt_d.step()
    opt_g.zero_grad(set_to_none=True)
    with frozen(d):
        total, adv, con, enc = generator_losses(g, d, x, cfg)
        total.backward()
    opt_g.step()
    return dict(discriminator_loss=float(d_loss.detach()), generator_loss=float(total.detach()),
                adversarial_loss=float(adv.detach()), contextual_loss=float(con.detach()),
                encoding_loss=float(enc.detach()))


def evaluate_anomaly(g, loader, normal_class, *, device=None):
    """Use all held-out test samples; larger latent MSE indicates an anomaly."""
    from sklearn.metrics import roc_auc_score

    device = resolve_device(device)
    was_training = g.training
    g.eval()
    records, inputs, reconstructions = [], [], []
    try:
        with torch.no_grad():
            for x, labels in loader:
                x = x.to(device)
                reconstructed, z, z_hat = g(x)
                scores = (z-z_hat).square().flatten(1).mean(1).cpu().numpy()
                errors = (x-reconstructed).square().flatten(1).mean(1).cpu().numpy()
                for label, score, error in zip(labels.tolist(), scores, errors):
                    records.append(dict(sample_index=len(records), label=int(label),
                                        is_anomaly=int(label != normal_class),
                                        anomaly_score=float(score), reconstruction_mse=float(error)))
                inputs.append(x.cpu())
                reconstructions.append(reconstructed.cpu())
    finally:
        g.train(was_training)
    if not records:
        raise ValueError("Empty evaluation dataset.")
    truths = [r["is_anomaly"] for r in records]
    if len(set(truths)) != 2:
        raise ValueError("AUC-ROC requires both normal and anomalous test examples.")
    auc = roc_auc_score(truths, [r["anomaly_score"] for r in records])
    return float(auc), records, torch.cat(inputs), torch.cat(reconstructions)


def reconstruction_examples(inputs, reconstructions, rows, out_dir, *, normal_class):
    """Rank reconstruction MSE over the entire test split rather than its last batch."""
    out_dir = Path(out_dir)
    order = np.argsort([r["reconstruction_mse"] for r in rows])
    n = min(5, len(order))
    for name, indices in [("best", order[:n]), ("worst", order[-n:][::-1])]:
        fig, ax = plt.subplots(2, n, figsize=(2*n, 4), squeeze=False)
        for col, idx in enumerate(indices):
            for row, images in enumerate((inputs, reconstructions)):
                ax[row, col].imshow(((images[idx, 0]+1)/2).clamp(0, 1), cmap="gray", vmin=0, vmax=1)
                ax[row, col].set_axis_off()
            ax[0, col].set_title(f"Digit {rows[idx]['label']}")
        fig.suptitle(f"Normal digit {normal_class}: {name} reconstruction MSE (full test split)")
        fig.tight_layout()
        fig.savefig(out_dir / f"{name}_reconstructions.png", dpi=150)
        plt.close(fig)


def train_anomaly_class(cfg, train_loader, test_loader, output_dir, normal_class, *, device=None):
    device = resolve_device(device)
    set_seed(cfg.seed)
    out = new_run_directory(output_dir)
    write_json(out / "config.json", dict(asdict(cfg), normal_class=normal_class))
    g, d = (m.to(device) for m in make_anomaly_models(cfg))
    opt_g = torch.optim.Adam(g.parameters(), lr=cfg.learning_rate, betas=(.5, .999))
    opt_d = torch.optim.Adam(d.parameters(), lr=cfg.learning_rate, betas=(.5, .999))
    history = []
    for epoch in range(1, cfg.epochs+1):
        g.train()
        d.train()
        sums, count = {}, 0
        for x, y in train_loader:
            if not torch.as_tensor(y).eq(normal_class).all():
                raise ValueError("Training data contained a non-normal class.")
            x = x.to(device)
            losses = anomaly_step(g, d, opt_g, opt_d, x, cfg)
            for name, value in losses.items():
                sums[name] = sums.get(name, 0.0) + len(x)*value
            count += len(x)
        if not count:
            raise ValueError("Empty normal-class training set.")
        history.append(dict(epoch=epoch, **{name: value/count for name, value in sums.items()}, examples=count))
        print(f"Normal class {normal_class} epoch {epoch}/{cfg.epochs} G={history[-1]['generator_loss']:.4f}")
        write_rows(out / "training_history.csv", history)
    auc, rows, inputs, recons = evaluate_anomaly(g, test_loader, normal_class, device=device)
    write_rows(out / "scores.csv", rows)
    reconstruction_examples(inputs, recons, rows, out, normal_class=normal_class)
    write_json(out / "metrics.json", dict(normal_class=normal_class, auc_roc=auc, test_samples=len(rows)))
    torch.save(dict(config=asdict(cfg), normal_class=normal_class,
                    generator=g.state_dict(), discriminator=d.state_dict()), out / "checkpoint.pt")
    return dict(normal_class=normal_class, auc_roc=auc)


def run_anomaly(cfg, train_data, test_data, output_dir, *, digits=range(10), workers=0, device=None):
    out = new_run_directory(output_dir)
    test_loader = make_loader(test_data, cfg.batch_size, workers=workers, device=device)
    results = []
    for normal in digits:
        loader = normal_class_loader(train_data, normal, cfg.batch_size, seed=cfg.seed,
                                     workers=workers, device=device)
        results.append(train_anomaly_class(cfg, loader, test_loader, out / f"digit_{normal}",
                                           normal, device=device))
        write_rows(out / "anomaly_detection.csv", results)
    return results
