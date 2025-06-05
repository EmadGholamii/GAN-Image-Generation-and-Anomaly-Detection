"""Training steps, checkpoints and logged losses for the three CIFAR-10 GANs."""
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .config import GANConfig
from .data import resolve_device, set_seed
from .models import make_gan
from .reporting import new_run_directory, write_json, write_rows


@contextmanager
def frozen(module):
    training = module.training
    params = list(module.parameters())
    states = [p.requires_grad for p in params]
    try:
        module.eval()
        for p in params:
            p.requires_grad_(False)
        yield
    finally:
        module.train(training)
        for p, state in zip(params, states):
            p.requires_grad_(state)


def sample_noise(cfg, n, device):
    return torch.randn(n, cfg.noise_dim, device=device)


def sample_labels(cfg, n, device):
    return torch.randint(cfg.num_classes, (n,), device=device) if cfg.family == "cgan" else None


def gradient_penalty(critic, real, fake):
    alpha = torch.rand(real.shape[0], 1, 1, 1, device=real.device, dtype=real.dtype)
    mixed = (alpha * real + (1 - alpha) * fake.detach()).requires_grad_(True)
    out = critic(mixed)
    grad, = torch.autograd.grad(out, mixed, grad_outputs=torch.ones_like(out), create_graph=True)
    return ((grad.flatten(1).norm(2, dim=1) - 1) ** 2).mean()


def bce_step(g, d, opt_g, opt_d, real, real_classes, cfg):
    batch, device = real.shape[0], real.device
    loss = nn.BCEWithLogitsLoss()
    labels = real_classes if cfg.family == "cgan" else None
    fake_labels = sample_labels(cfg, batch, device)
    noise = sample_noise(cfg, batch, device)
    with torch.no_grad():
        fake = g(noise, fake_labels)
    if cfg.family == "cgan":
        real_target = 0.8 + 0.2 * torch.rand(batch, device=device)
        fake_target = 0.2 * torch.rand(batch, device=device)
    else:
        real_target = torch.full((batch,), cfg.real_label, device=device)
        fake_target = torch.zeros(batch, device=device)
    opt_d.zero_grad(set_to_none=True)
    d_loss = loss(d(real, labels), real_target) + loss(d(fake, fake_labels), fake_target)
    d_loss.backward()
    opt_d.step()

    opt_g.zero_grad(set_to_none=True)
    with frozen(d):
        fake = g(noise, fake_labels)
        # One-sided label smoothing only applies to the discriminator.
        g_loss = loss(d(fake, fake_labels), torch.ones(batch, device=device))
        g_loss.backward()
    opt_g.step()
    return float(d_loss.detach()), float(g_loss.detach()), None


def wasserstein_step(g, d, opt_g, opt_d, real, cfg):
    batch, device = real.shape[0], real.device
    ds, penalties = [], []
    for _ in range(cfg.critic_steps):
        opt_d.zero_grad(set_to_none=True)
        with torch.no_grad():
            fake = g(sample_noise(cfg, batch, device))
        gp = gradient_penalty(d, real, fake)
        d_loss = d(fake).mean() - d(real).mean() + cfg.lambda_gp * gp
        d_loss.backward()
        opt_d.step()
        ds.append(float(d_loss.detach()))
        penalties.append(float(gp.detach()))
    opt_g.zero_grad(set_to_none=True)
    with frozen(d):
        fake = g(sample_noise(cfg, batch, device))
        g_loss = -d(fake).mean()
        g_loss.backward()
    opt_g.step()
    return sum(ds)/len(ds), float(g_loss.detach()), sum(penalties)/len(penalties)


def save_grid(g, noise, labels, path, nrow=8):
    from torchvision.utils import save_image

    was_training = g.training
    try:
        g.eval()
        with torch.no_grad():
            grid = (g(noise, labels).cpu() + 1) / 2
        save_image(grid.clamp(0, 1), str(path), nrow=nrow)
    finally:
        g.train(was_training)


def train_gan(cfg, loader, output_dir, *, device=None, sample_every=10):
    device = resolve_device(device)
    set_seed(cfg.seed)
    out = new_run_directory(output_dir)
    (out / "samples").mkdir()
    write_json(out / "config.json", asdict(cfg))
    g, d = (m.to(device) for m in make_gan(cfg))
    opt_g = torch.optim.Adam(g.parameters(), lr=cfg.lr_g, betas=(cfg.beta1, cfg.beta2))
    opt_d = torch.optim.Adam(d.parameters(), lr=cfg.lr_d, betas=(cfg.beta1, cfg.beta2))
    fixed_n = 64 if cfg.family != "cgan" else cfg.num_classes * 4
    fixed_noise = sample_noise(cfg, fixed_n, device)
    fixed_labels = (torch.arange(cfg.num_classes, device=device).repeat_interleave(4)
                    if cfg.family == "cgan" else None)
    history = []
    for epoch in range(1, cfg.epochs + 1):
        g.train()
        d.train()
        s_d = s_g = s_gp = 0.0
        count = 0
        for real, y in loader:
            real, y = real.to(device), y.to(device)
            batch = real.shape[0]
            # Conditional projection BatchNorm requires more than one example in training.
            if cfg.family == "cgan" and batch < 2:
                continue
            if cfg.family == "wgan_gp":
                dl, gl, gp = wasserstein_step(g, d, opt_g, opt_d, real, cfg)
            else:
                dl, gl, gp = bce_step(g, d, opt_g, opt_d, real, y, cfg)
            s_d += dl * batch
            s_g += gl * batch
            s_gp += (gp or 0) * batch
            count += batch
        if not count:
            raise ValueError("No usable training examples.")
        row = dict(epoch=epoch, discriminator_loss=s_d/count, generator_loss=s_g/count,
                   gradient_penalty=s_gp/count if cfg.family == "wgan_gp" else "", examples=count)
        history.append(row)
        print(f"Epoch {epoch:03d}/{cfg.epochs:03d} D={row['discriminator_loss']:.4f} G={row['generator_loss']:.4f}")
        write_rows(out / "training_history.csv", history)
        if epoch == 1 or epoch == cfg.epochs or (sample_every > 0 and epoch % sample_every == 0):
            save_grid(g, fixed_noise, fixed_labels, out / "samples" / f"epoch_{epoch:03d}.png",
                      nrow=4 if cfg.family == "cgan" else 8)
    torch.save(dict(config=asdict(cfg), generator=g.state_dict(), discriminator=d.state_dict(),
                    completed_epochs=cfg.epochs), out / "checkpoint.pt")
    return g, d, history


def load_generator(checkpoint, *, device=None):
    device = resolve_device(device)
    state = torch.load(Path(checkpoint), map_location=device, weights_only=True)
    cfg = GANConfig(**state["config"])
    g, _ = make_gan(cfg)
    g.load_state_dict(state["generator"])
    return g.to(device).eval(), cfg
