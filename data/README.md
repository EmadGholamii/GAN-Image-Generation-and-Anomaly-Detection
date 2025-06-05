# Data

The source submission did not include dataset archives or trained weights. They are intentionally excluded from Git.

The PyTorch experiment CLI downloads CIFAR-10 (32×32 RGB images, 10 classes) and MNIST (digits 0–9) via torchvision under this directory on first use.

- CIFAR-10: use the official 50,000 training / 10,000 test split in new experiments. Normalize to [-1,1]; ignore labels for unconditional GANs, and use labels for cGAN.
- MNIST: resize to 32×32, normalize grayscale to [-1,1], select only the normal digit from training and retain all digits in the official test split.
- Follow the upstream dataset terms. See [references](../docs/references.md).

For offline training, download the datasets into this directory beforehand. A network connection may be necessary for Inception and ResNet weights at first use. Dataset files, trained weights and fresh runs are ignored by Git.
