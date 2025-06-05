# GAN Image Generation and Anomaly Detection

A university deep-learning study of generative adversarial networks on CIFAR-10 and GANomaly-inspired, one-class anomaly detection on MNIST. The project includes archived experimental evidence and a reorganized PyTorch pipeline for future experiments.

![Archived DCGAN real and generated samples](results/generated_images/original/dcgan_baseline_100ep_real_vs_fake.png)

## Project scope

- **DCGAN:** baseline and sensitivity experiments for latent noise dimension, batch normalization, label smoothing and activation functions.
- **Conditional GAN:** class-conditioned generation using CIFAR-10 label embeddings.
- **WGAN-GP:** Wasserstein adversarial objective with gradient penalty.
- **Feature visualization:** real/generated image embeddings from ResNet-18, displayed using t-SNE.
- **GANomaly-inspired MNIST:** shared-encoder reconstruction and class-wise anomaly scoring using latent MSE.

## Archived results

The following values come from the supplied notebook outputs, not new training. The archive contains 11 unique CIFAR-10 GAN experiments, 1,900 logged loss records, 10 digit-specific AUC-ROC scores and 54 unique original images. Four reference-sweep notebooks were identical copies of the same original run; their aliases are documented, not counted as four independent trials.

| Model / configuration | Epochs | IS (mean ± std) | FID |
| --- | ---: | ---: | ---: |
| DCGAN baseline | 100 | 6.3754 ± 0.3230 | 43.7278 |
| DCGAN sweep reference | 60 | 6.1138 ± 0.2150 | 48.3511 |
| DCGAN noise dimension 64 | 60 | 6.0499 ± 0.1725 | 51.1313 |
| DCGAN noise dimension 150 | 60 | 5.9204 ± 0.2025 | 50.3083 |
| DCGAN without batch normalization | 60 | 3.8408 ± 0.1099 | 85.7493 |
| DCGAN label smoothing 0.8 | 60 | 5.8675 ± 0.2160 | 59.5751 |
| DCGAN label smoothing 0.9 | 60 | 6.2104 ± 0.2938 | 49.2857 |
| DCGAN LeakyReLU / Tanh | 60 | 4.4917 ± 0.1891 | 83.6337 |
| DCGAN ReLU / ReLU | 60 | 6.1094 ± 0.2312 | 46.6067 |
| cGAN | 100 | Not recorded | Not recorded |
| WGAN-GP | 60 | 5.8947 ± 0.2662 | 69.0370* |

*Historical WGAN-GP FID used incorrectly scaled real images. It must not be interpreted as a controlled comparison with DCGAN. The original CIFAR-10 training notebooks combined training and test images. The 100-epoch DCGAN baseline also differs in training budget from the 60-epoch sensitivity study.*

![Archived DCGAN metrics](results/figures/historical_dcgan_metrics.png)

Conditional generation example:

![Archived cGAN samples conditioned on bird](results/generated_images/original/cgan_class_2_bird.png)

The historical MNIST AUC-ROC ranges from 0.5723 (normal digit 8) to 0.9560 (normal digit 1). Mean AUC across the ten supplied class-wise runs is 0.7746. These are stored results of the original implementation.

![Archived MNIST AUC-ROC by normal digit](results/figures/historical_anomaly_auc.png)

Read the [results guide](results/README.md) for all recorded values and image provenance, and [methodology](docs/methodology.md) for limitations and code changes.

## Repository layout

```text
notebooks/               Seven organized experiment notebooks
src/                     Models, datasets, training, metrics and experiment CLI
data/README.md            Dataset acquisition and expected locations
results/
  figures/               Original plots and derived historical summaries
  generated_images/      Preserved sample and reconstruction grids
  metrics.csv            Original GAN IS/FID measurements (where recorded)
  training_history.csv   Original loss records with logging scope
  anomaly_detection.csv  Original per-digit MNIST AUC-ROC
  *_index.csv            Source and exact image provenance
docs/                    Methodology, limitations and paper references
tests/                   Offline unit and smoke tests
```

## Getting started

Use Python 3.10+ and install a matching PyTorch / torchvision build for your CPU or GPU. A GPU is strongly recommended for complete training. Run commands from the repository root.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

The test suite uses synthetic inputs and does not download datasets or model weights. The notebooks start in **archive viewing mode** and do not silently launch expensive training. Set the relevant `RUN_EXPERIMENT` flag only when ready.

### Train and evaluate

```bash
# Basic training smoke run (downloads CIFAR-10)
python -m src.experiments train --preset dcgan_baseline_100ep --epochs 1 --run-name dcgan_smoke

# Full baseline with evaluation
python -m src.experiments train --preset dcgan_baseline_100ep --evaluate

# Other architectures
python -m src.experiments train --preset cgan
python -m src.experiments train --preset wgan_gp --evaluate

# Separate evaluation of a trained local checkpoint
python -m src.experiments evaluate --checkpoint results/runs/dcgan_smoke/checkpoint.pt

# t-SNE on a trained generator
python -m src.experiments tsne --checkpoint results/runs/dcgan_smoke/checkpoint.pt

# MNIST class-wise anomaly detection
python -m src.experiments anomaly --digits 0 1 2 3 4 5 6 7 8 9
```

Use `python -m src.experiments train --help` for preset names and options. Fresh outputs are written below `results/runs/`. Existing run directories are protected against accidental overwrites; use a different run name or output path for repeat experiments. New checkpoint files contain model state and configuration; they are not included in this repository. Evaluation and t-SNE require pretrained Inception/ResNet weights, downloaded by the relevant libraries on first use.

### Notebooks

| Notebook | Purpose |
| --- | --- |
| [01 DCGAN baseline](notebooks/01_dcgan_baseline.ipynb) | Architecture and baseline training |
| [02 Model evaluation](notebooks/02_model_evaluation.ipynb) | Historical IS/FID and local-checkpoint evaluation |
| [03 Hyperparameter analysis](notebooks/03_hyperparameter_analysis.ipynb) | Eight distinct 60-epoch configurations |
| [04 Conditional GAN](notebooks/04_conditional_gan.ipynb) | Generation for all ten CIFAR-10 classes |
| [05 WGAN-GP](notebooks/05_wgan_gp.ipynb) | Critic and gradient penalty |
| [06 Feature visualization](notebooks/06_feature_visualization.ipynb) | ResNet-18 features and t-SNE |
| [07 GANomaly MNIST](notebooks/07_ganomaly_mnist.ipynb) | One-class training, AUC and reconstructions |

## Reproducibility and limitations

The rewritten pipeline trains on CIFAR-10's official training split and evaluates on its official test split, standardizes image ranges, uses exact sample counts, repairs WGAN-GP's critic/gradient-penalty implementation and GANomaly's adversarial gradient path, and makes seed and hyperparameters explicit. It uses epoch-average fresh training losses. The MNIST decoder and input use matching ranges; plotted fresh reconstructions are selected from the full evaluation split.

These methodological corrections mean the historical scores should not be expected to match new runs. They have not been independently reproduced through full training. The metric and feature extraction stages require pretrained model weights and network access on first use. Full original checkpoints and a separate student-authored report were not provided. The reference paper and university assignment are cited rather than redistributed. See [references](docs/references.md).
