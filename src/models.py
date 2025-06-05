"""Model architectures adapted from the submitted PyTorch experiments."""
import torch
from torch import nn
from torch.nn.utils import spectral_norm

from .config import GANConfig, AnomalyConfig


def activation(name):
    if name == "relu":
        return nn.ReLU(inplace=False)
    if name == "leakyrelu":
        return nn.LeakyReLU(0.2, inplace=False)
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unknown activation: {name}")


def init_weights(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
        # Spectral normalization stores the learnable weight as weight_orig.
        nn.init.normal_(getattr(module, "weight_orig", module.weight), 0.0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def up_block(cin, cout, name, bn=True, first=False):
    return [nn.ConvTranspose2d(cin, cout, 4, 1 if first else 2, 0 if first else 1, bias=False),
            *([nn.BatchNorm2d(cout)] if bn else []), activation(name)]


def down_block(cin, cout, name, bn=False, spectral=False):
    conv = nn.Conv2d(cin, cout, 4, 2, 1, bias=False)
    return [spectral_norm(conv) if spectral else conv,
            *([nn.BatchNorm2d(cout)] if bn else []), activation(name)]


class DCGenerator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.noise_dim = cfg.noise_dim
        b = cfg.base_channels
        a, bn = cfg.generator_activation, cfg.batch_norm
        self.main = nn.Sequential(*up_block(cfg.noise_dim, 4*b, a, bn, first=True),
                                  *up_block(4*b, 2*b, a, bn),
                                  *up_block(2*b, b, a, bn),
                                  nn.ConvTranspose2d(b, 3, 4, 2, 1, bias=False), nn.Tanh())

    def forward(self, noise, labels=None):
        return self.main(noise.reshape(noise.shape[0], self.noise_dim, 1, 1))


class DCDiscriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        b = cfg.base_channels
        a, bn = cfg.discriminator_activation, cfg.batch_norm
        self.main = nn.Sequential(*down_block(3, b, a),
                                  *down_block(b, 2*b, a, bn),
                                  *down_block(2*b, 4*b, a, bn),
                                  nn.Conv2d(4*b, 1, 4, 1, 0, bias=False))

    def forward(self, image, labels=None):
        # Raw logits pair with BCEWithLogitsLoss.
        return self.main(image).flatten()


class ConditionalGenerator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        b = max(cfg.base_channels // 2, 1)
        self.label_embedding = nn.Embedding(cfg.num_classes, cfg.label_embedding)
        self.proj_channels = 4*b
        size = self.proj_channels * 4 * 4
        self.noise_proj = nn.Sequential(nn.Linear(cfg.noise_dim, size), nn.BatchNorm1d(size), nn.ReLU())
        self.label_proj = nn.Sequential(nn.Linear(cfg.label_embedding, size), nn.BatchNorm1d(size), nn.ReLU())
        self.main = nn.Sequential(*up_block(8*b, 4*b, "relu"),
                                  *up_block(4*b, 2*b, "relu"),
                                  *up_block(2*b, b, "relu"),
                                  nn.Conv2d(b, 3, 3, 1, 1, bias=False), nn.Tanh())

    def forward(self, noise, labels):
        n = self.noise_proj(noise.flatten(1)).reshape(-1, self.proj_channels, 4, 4)
        l = self.label_proj(self.label_embedding(labels)).reshape_as(n)
        return self.main(torch.cat([n, l], dim=1))


class ConditionalDiscriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        b = cfg.base_channels
        self.label_embedding = nn.Embedding(cfg.num_classes, 32 * 32)
        self.main = nn.Sequential(*down_block(4, b, "leakyrelu", spectral=True),
                                  *down_block(b, 2*b, "leakyrelu", bn=True, spectral=True),
                                  *down_block(2*b, 4*b, "leakyrelu", bn=True, spectral=True),
                                  spectral_norm(nn.Conv2d(4*b, 1, 4, 1, 0, bias=False)))

    def forward(self, image, labels):
        label_map = self.label_embedding(labels).reshape(-1, 1, 32, 32)
        return self.main(torch.cat([image, label_map], dim=1)).flatten()


class WGANGenerator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.noise_dim = cfg.noise_dim
        b = cfg.base_channels
        self.main = nn.Sequential(*up_block(cfg.noise_dim, 8*b, "relu", first=True),
                                  *up_block(8*b, 4*b, "relu"),
                                  *up_block(4*b, 2*b, "relu"),
                                  *up_block(2*b, b, "relu"),
                                  nn.Conv2d(b, 3, 3, 1, 1, bias=False), nn.Tanh())

    def forward(self, noise, labels=None):
        return self.main(noise.reshape(-1, self.noise_dim, 1, 1))


class WassersteinCritic(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        b = cfg.base_channels
        # No batch normalization: GP should depend on individual samples.
        self.main = nn.Sequential(*down_block(3, b, "leakyrelu"),
                                  *down_block(b, 2*b, "leakyrelu"),
                                  *down_block(2*b, 4*b, "leakyrelu"),
                                  *down_block(4*b, 8*b, "leakyrelu"),
                                  nn.Conv2d(8*b, 1, 2, 1, 0, bias=False))

    def forward(self, image, labels=None):
        return self.main(image).flatten()


def make_gan(cfg):
    factories = {"dcgan": (DCGenerator, DCDiscriminator),
                 "cgan": (ConditionalGenerator, ConditionalDiscriminator),
                 "wgan_gp": (WGANGenerator, WassersteinCritic)}
    gen, disc = factories[cfg.family]
    g, d = gen(cfg), disc(cfg)
    g.apply(init_weights)
    d.apply(init_weights)
    return g, d


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        b = cfg.base_channels
        self.main = nn.Sequential(*down_block(1, b, "leakyrelu"),
                                  *down_block(b, 2*b, "leakyrelu", bn=True),
                                  *down_block(2*b, 4*b, "leakyrelu", bn=True),
                                  nn.Flatten(), nn.Linear(4*b*4*4, cfg.latent_dim))

    def forward(self, x):
        return self.main(x)


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        b = cfg.base_channels
        self.main = nn.Sequential(nn.Linear(cfg.latent_dim, 4*b*4*4),
                                  nn.Unflatten(1, (4*b, 4, 4)),
                                  *up_block(4*b, 2*b, "relu"),
                                  *up_block(2*b, b, "relu"),
                                  nn.ConvTranspose2d(b, 1, 4, 2, 1), nn.Tanh())

    def forward(self, z):
        return self.main(z)


class GANomalyGenerator(nn.Module):
    """Assignment-inspired shared encoder, not a byte-for-byte paper reproduction."""
    def __init__(self, cfg):
        super().__init__()
        self.encoder = Encoder(cfg)
        self.decoder = Decoder(cfg)

    def forward(self, x):
        z = self.encoder(x)
        reconstruction = self.decoder(z)
        z_hat = self.encoder(reconstruction)
        return reconstruction, z, z_hat


class AnomalyDiscriminator(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        b = cfg.base_channels
        self.features = nn.Sequential(*down_block(1, b, "leakyrelu"),
                                      *down_block(b, 2*b, "leakyrelu", bn=True),
                                      *down_block(2*b, 4*b, "leakyrelu", bn=True),
                                      nn.Flatten())
        self.classifier = nn.Linear(4*b*4*4, 1)

    def forward(self, x, return_features=False):
        features = self.features(x)
        logits = self.classifier(features).flatten()
        return (logits, features) if return_features else logits


def make_anomaly_models(cfg):
    g, d = GANomalyGenerator(cfg), AnomalyDiscriminator(cfg)
    g.apply(init_weights)
    d.apply(init_weights)
    return g, d
