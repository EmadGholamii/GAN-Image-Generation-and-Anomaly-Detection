from dataclasses import replace
from pathlib import Path
import csv
import hashlib
import math

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.config import PRESETS, GANConfig, AnomalyConfig, SWEEP_NAMES
from src.data import normal_class_loader
from src.models import make_gan, make_anomaly_models
from src.training import (bce_step, wasserstein_step, gradient_penalty,
                          train_gan, load_generator, frozen)
from src.evaluation import to_uint8, generated_batches, real_batches
from src.features import feature_input
from src.anomaly import generator_losses, train_anomaly_class


@pytest.fixture(autouse=True, scope="session")
def threads():
    saved = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(saved)


@pytest.mark.parametrize("name", ["dcgan_baseline_100ep", "dcgan_noise_64", "dcgan_noise_150", "cgan", "wgan_gp"])
def test_gan_shapes_and_range(name):
    cfg = replace(PRESETS[name], base_channels=4)
    g, d = make_gan(cfg)
    g.eval()
    labels = torch.tensor([1, 2]) if cfg.family == "cgan" else None
    samples = g(torch.randn(2, cfg.noise_dim), labels)
    assert samples.shape == (2, 3, 32, 32)
    assert samples.min() >= -1 and samples.max() <= 1
    assert d(samples, labels).shape == (2,)


@pytest.mark.parametrize("family", ["dcgan", "cgan", "wgan_gp"])
def test_training_step(family):
    cfg = replace(PRESETS[family if family != "dcgan" else "dcgan_baseline_100ep"],
                  base_channels=4, noise_dim=8)
    g, d = make_gan(cfg)
    opt_g, opt_d = torch.optim.Adam(g.parameters(), lr=1e-3), torch.optim.Adam(d.parameters(), lr=1e-3)
    before = next(g.parameters()).detach().clone()
    images, labels = torch.rand(3, 3, 32, 32)*2-1, torch.tensor([0, 1, 2])
    if family == "wgan_gp":
        assert not any(isinstance(m, torch.nn.BatchNorm2d) for m in d.modules())
        gp = gradient_penalty(d, images, images.flip(0))
        assert torch.isfinite(gp) and gp >= 0
        dl, gl, penalty = wasserstein_step(g, d, opt_g, opt_d, images, cfg)
        assert math.isfinite(penalty)
    else:
        dl, gl, _ = bce_step(g, d, opt_g, opt_d, images, labels, cfg)
    assert math.isfinite(dl) and math.isfinite(gl)
    assert not torch.equal(before, next(g.parameters()).detach())


def test_exact_batch_counts_and_pixel_conversion():
    cfg = replace(GANConfig(), noise_dim=8, base_channels=4)
    g, _ = make_gan(cfg)
    batches = list(generated_batches(g, cfg, 7, 3, device="cpu"))
    assert [len(x) for x in batches] == [3, 3, 1]
    assert g.training
    loader = DataLoader(TensorDataset(torch.zeros(8, 3, 32, 32), torch.zeros(8)), batch_size=3)
    assert [len(x) for x in real_batches(loader, 7)] == [3, 3, 1]
    with pytest.raises(ValueError):
        list(real_batches(loader, 9))
    assert to_uint8(torch.tensor([-1., 0., 1.])).tolist() == [0,128,255]
    assert feature_input(torch.zeros(2,3,32,32)).shape == (2,3,224,224)


def test_checkpoint_and_fresh_run(tmp_path):
    cfg = replace(GANConfig(), noise_dim=8, base_channels=4, epochs=1, batch_size=2)
    loader = DataLoader(TensorDataset(torch.rand(4,3,32,32)*2-1, torch.zeros(4,dtype=torch.long)), batch_size=2)
    out = tmp_path / "run"
    g, _, history = train_gan(cfg, loader, out, device="cpu")
    reloaded, restored = load_generator(out / "checkpoint.pt", device="cpu")
    g.eval()
    z = torch.randn(2, cfg.noise_dim)
    assert restored == cfg and torch.allclose(g(z), reloaded(z))
    assert len(history) == 1 and (out / "samples/epoch_001.png").exists()
    with pytest.raises(FileExistsError):
        train_gan(cfg, loader, out, device="cpu")


def test_ganomaly_adversarial_gradient():
    cfg = AnomalyConfig(base_channels=4, latent_dim=8, weight_adv=1, weight_con=0, weight_enc=0)
    g, d = make_anomaly_models(cfg)
    with frozen(d):
        x = torch.rand(3,1,32,32)*2-1
        total, adv, con, enc = generator_losses(g, d, x, cfg)
        total.backward()
        assert adv.isfinite() and con.isfinite() and enc.isfinite()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in g.decoder.parameters())
        assert all(p.grad is None for p in d.parameters())


def test_ganomaly_one_class_end_to_end(tmp_path):
    cfg = AnomalyConfig(epochs=1, batch_size=2, base_channels=4, latent_dim=8)
    data = TensorDataset(torch.rand(8,1,32,32)*2-1, torch.tensor([0,0,1,0,1,1,0,1]))
    loader = normal_class_loader(data, 0, 2, device="cpu")
    assert len(loader.dataset) == 4
    assert all(y.eq(0).all() for _, y in loader)
    out = tmp_path / "digit0"
    result = train_anomaly_class(cfg, loader, DataLoader(data, batch_size=3), out, 0, device="cpu")
    assert 0 <= result["auc_roc"] <= 1
    assert (out / "best_reconstructions.png").exists()
    assert (out / "worst_reconstructions.png").exists()
    with (out / "scores.csv").open() as f:
        assert len(list(csv.DictReader(f))) == len(data)


def test_historical_outputs():
    root = Path(__file__).resolve().parents[1] / "results"
    def rows(name):
        with (root / name).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    metrics = rows("metrics.csv")
    assert len(metrics) == 11 and len(SWEEP_NAMES) == 8
    assert sum(bool(r["fid"]) for r in metrics) == 10
    assert len(rows("training_history.csv")) == 1900
    assert len(rows("anomaly_detection.csv")) == 10
    manifest = rows("original_image_index.csv")
    assert len(manifest) == 63 and len({r["sha256"] for r in manifest}) == 54
    assert len(rows("source_notebook_index.csv")) == 16
    for r in manifest:
        assert hashlib.sha256((root / r["file"]).read_bytes()).hexdigest() == r["sha256"]
