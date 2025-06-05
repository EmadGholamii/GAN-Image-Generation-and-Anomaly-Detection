# Methodology and reproducibility

## Source inventory

The supplied submission contained 16 Jupyter notebooks, the course assignment and the GANomaly paper. Four hyperparameter-reference notebooks have identical bytes (same code and outputs); thus 13 unique source notebooks map into seven curated notebooks. The eight distinct sensitivity runs share the 60-epoch reference as their comparison point. The 100-epoch baseline is separate. The original standalone assignment and paper PDFs are not included in the repository; no separate student-authored report or weights were supplied.

## Original experiments and interpretation

| Study | Original design / evidence |
| --- | --- |
| DCGAN baseline | 100 epochs; latent dimension 100; batch size 256; learning rate 1e-4; Adam beta1=0.5. The supplied notebook reports IS 6.3754 ± 0.3230 and FID 43.7278. |
| Sensitivity | Eight distinct 60-epoch settings (the shared reference plus two noise dimensions, no BN, two smoothing levels and two alternative activation pairs). |
| cGAN | 100 epochs; 10 labels; embedding dimension 50; generator/discriminator learning rates 1e-4 / 4e-4; spectral normalization in discriminator and randomized smoothing. Class-specific sample grids exist for every CIFAR-10 class. |
| WGAN-GP | 60 epochs; noise dimension 100; Adam betas (0,0.9); gradient penalty coefficient 10; one critic update per generator update. The original notebook reported IS 5.8947 and FID 69.0370, but its real-image metric conversion was incorrect. |
| Feature comparison | ResNet-18 embedding and t-SNE of 500 real and 500 generated examples. Stored plot only: checkpoint and per-image feature vectors were not supplied. |
| GANomaly-inspired | MNIST resized to 32×32. Train an encoder–decoder–encoder (shared encoder) on each normal digit for 35 epochs; evaluate all test labels via latent-space MSE and ROC-AUC. |

The 60-epoch reference has IS 6.1138 and FID 48.3511. Within these archived runs, removing BN and using LeakyReLU/Tanh gave substantially worse FID, while ReLU/ReLU produced FID 46.6067 (IS 6.1094). Label smoothing 0.9 gave IS 6.2104 but FID 49.2857; the 0.8 setting had lower recorded quality. Noise dimension 100 had the lowest recorded FID among the three noise-size runs. These are single-run observations, not statistically established superiority; no repeated random seeds or matched uncertainty estimates were supplied.

## Corrections in the reorganized implementation

- **Data splits:** original CIFAR-10 code concatenated both official splits during training. The new loaders retain train and test splits independently. MNIST continues to train only on a designated normal class and tests on all digits.
- **Evaluation:** Inception Score and FID use equal, exact-size sets of generated and held-out real images, converting both from [-1,1] to uint8 [0,255]. The original WGAN-GP real input was normalized then multiplied by 255 with negative values clipped, and a 32-image batch size could take 5,024 instead of the nominal 5,000 samples. Its saved FID is therefore retained but not directly comparable.
- **DCGAN/cGAN:** model parameters and latent dimensions are explicit, not notebook globals. BCEWithLogitsLoss combines the original sigmoid/BCE numerically, the generator's target is 1 instead of the discriminator's smoothed target, and discriminator parameters are frozen in generator updates. Sample generation temporarily uses evaluation mode. The shared 60-epoch reference is one preset rather than four duplicated runs.
- **WGAN-GP:** the original checkpoint folder variable was undefined; the new trainer creates its own run and sample directories. Batch normalization is removed from the critic to eliminate cross-sample coupling in the gradient penalty. The penalty uses autograd on interpolated real/detached fake inputs. The original n_critic=1 is retained in the preset (configurable in GANConfig), rather than silently increasing training budget.
- **Loss logs:** the new trainer records sample-weighted epoch averages. The original DCGAN curves used last-batch values while text logs sampled batch indices 0, 100 and 200; cGAN logs were epoch means, and WGAN-GP printed last-batch values. Original images and raw logged values are not changed.
- **GANomaly-inspired:** use a shared encoder as specified by the exercise; the reference paper uses two encoder subnetworks. The original generator's adversarial objective detached the reconstruction before computing discriminator outputs, cutting the adversarial gradient to the generator. The corrected loss matches intermediate discriminator features with D frozen and fake features differentiable. Use L1 contextual loss and latent MSE, with weights 1:50:1 as in the original code. Normalize MNIST to match Tanh output; rank reconstruction error over the entire test split rather than just the last batch. Original reconstructions remain labeled as last-batch historical examples, not proof of correct/incorrect classification.
- **t-SNE:** use the explicitly trained local checkpoint (none supplied), current ResNet-18 weights API, identical feature preprocessing for real/fake images, and compatible t-SNE iteration parameters. A 2D embedding is qualitative and does not by itself establish distribution equality.
- **Reproduction:** fixed seeds improve repeatability but do not guarantee bitwise-identical GPU outputs. New checkpoints, metrics, and plots are kept under results/runs; no historical metrics are overwritten. First-time dataset and metric/feature-weight downloads need network access.

## Conceptual discussion (documentation, not additional experiments)

GANs learn a generator through competition with a discriminator or critic. They can generate sharp, plausible-looking samples but can exhibit mode collapse, unstable optimization and limited diversity. Variational autoencoders optimize a probabilistic reconstruction and regularization objective, typically offering an explicit latent representation and simpler training, although conventional pixel-level losses can yield smoother samples.

In an adversarial framework, an overpowering discriminator or poor gradient signal can prevent useful generator learning. Monitoring both losses, generated diversity, held-out FID and IS is more informative than relying on a single loss curve. Wasserstein objectives with a gradient penalty, controlled learning rates, normalization chosen for the objective, appropriate critic updates and multiple seeds are useful directions for future study. The existing cGAN sample grids show class-conditioned outputs, not a measured classification accuracy. No VAE or additional comparative run is supplied.

## Validation scope

Static notebook validation and synthetic CPU tests cover shape/range, gradient flow, training updates, checkpoints, data filtering, exact sample counts and historical provenance. FID/IS with downloaded Inception weights, t-SNE with downloaded ResNet-18 weights, and complete CIFAR-10/MNIST training are not claimed to have been executed in this packaging process. See the [archived results guide](../results/README.md) and [references](references.md).
