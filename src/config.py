"""Experiment presets based on the submitted notebooks."""
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class GANConfig:
    name: str = "dcgan_baseline_100ep"
    family: str = "dcgan"
    epochs: int = 100
    batch_size: int = 256
    noise_dim: int = 100
    base_channels: int = 128
    batch_norm: bool = True
    generator_activation: str = "relu"
    discriminator_activation: str = "leakyrelu"
    real_label: float = 1.0
    lr_g: float = 1e-4
    lr_d: float = 1e-4
    beta1: float = 0.5
    beta2: float = 0.999
    label_embedding: int = 50
    num_classes: int = 10
    lambda_gp: float = 10.0
    critic_steps: int = 1
    seed: int = 42

    def __post_init__(self):
        if self.family not in {"dcgan", "cgan", "wgan_gp"}:
            raise ValueError(f"Unknown family: {self.family}")
        if min(self.epochs, self.batch_size, self.noise_dim, self.base_channels,
               self.critic_steps, self.num_classes, self.label_embedding) < 1:
            raise ValueError("Counts must be positive.")
        if not 0 < self.real_label <= 1:
            raise ValueError("real_label must be in (0, 1].")


BASELINE = GANConfig()
REFERENCE = replace(BASELINE, name="dcgan_reference_60ep", epochs=60)
PRESETS = {
    BASELINE.name: BASELINE,
    REFERENCE.name: REFERENCE,
    "dcgan_noise_64": replace(REFERENCE, name="dcgan_noise_64", noise_dim=64),
    "dcgan_noise_150": replace(REFERENCE, name="dcgan_noise_150", noise_dim=150),
    "dcgan_no_batchnorm": replace(REFERENCE, name="dcgan_no_batchnorm", batch_norm=False),
    "dcgan_smoothing_08": replace(REFERENCE, name="dcgan_smoothing_08", real_label=0.8),
    "dcgan_smoothing_09": replace(REFERENCE, name="dcgan_smoothing_09", real_label=0.9),
    "dcgan_leakyrelu_tanh": replace(REFERENCE, name="dcgan_leakyrelu_tanh",
                                   generator_activation="leakyrelu", discriminator_activation="tanh"),
    "dcgan_relu_relu": replace(REFERENCE, name="dcgan_relu_relu", discriminator_activation="relu"),
    "cgan": replace(BASELINE, name="cgan", family="cgan", lr_d=4e-4),
    "wgan_gp": replace(REFERENCE, name="wgan_gp", family="wgan_gp", base_channels=64,
                       beta1=0.0, beta2=0.9),
}
SWEEP_NAMES = tuple(n for n, cfg in PRESETS.items() if cfg.family == "dcgan" and n != BASELINE.name)


@dataclass(frozen=True)
class AnomalyConfig:
    epochs: int = 35
    batch_size: int = 64
    latent_dim: int = 100
    base_channels: int = 64
    learning_rate: float = 2e-4
    weight_adv: float = 1.0
    weight_con: float = 50.0
    weight_enc: float = 1.0
    seed: int = 42

    def __post_init__(self):
        if min(self.epochs, self.batch_size, self.latent_dim, self.base_channels) < 1:
            raise ValueError("Counts must be positive.")
