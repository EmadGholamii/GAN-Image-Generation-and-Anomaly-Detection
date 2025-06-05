# Archived results and provenance

All CSV values and original image files in this directory come from the 16 supplied Jupyter notebooks. The 11 unique CIFAR-10 GAN experiments include 9 DCGAN configurations, one cGAN and one WGAN-GP. Four identical reference notebooks map to one 60-epoch experiment; they are not independent replicates.

| File | Contents |
| --- | --- |
| [metrics.csv](metrics.csv) | 11 unique GAN runs, of which 10 recorded IS and FID; cGAN fields are intentionally empty. Historical WGAN-GP FID is not directly comparable. |
| [training_history.csv](training_history.csv) | 1,900 observed loss log lines: sampled DCGAN batches, cGAN epoch means and WGAN-GP final batch per epoch. |
| [anomaly_detection.csv](anomaly_detection.csv) | AUC-ROC for each normal digit (10 entries), latent MSE anomaly score. |
| [source_notebook_index.csv](source_notebook_index.csv) | 16 source notebook paths, file digests, canonical source and mapped run. |
| [original_image_index.csv](original_image_index.csv) | 63 source image occurrences mapping to 54 byte-unique images (SHA-256, source cell/output indices and dimensions). |

## Figures

- [Historical DCGAN metric summary](figures/historical_dcgan_metrics.png) and [historical AUC summary](figures/historical_anomaly_auc.png): newly drawn from CSV, not new experiments. Generate again with `python -m src.plot_historical`.
- [Original figures](figures/original/): original notebook loss plots and t-SNE plot. Original DCGAN loss graphs are based on epoch-final batches, not on the sampled-batch CSV records.
- [Original generated images](generated_images/original/): real/generated grids, 10 conditional class grids, WGAN-GP samples, MNIST input samples and 20 reconstruction grids. The original reconstruction grids show extreme reconstruction errors **within the last test batch only**.

## Data quality

The original GAN code trained on CIFAR-10 train+test; the WGAN-GP metric additionally clipped normalized real pixels incorrectly. Read [methodology](../docs/methodology.md) before comparing. The historical cGAN notebook did not save quantitative IS/FID. All existing numbers and images are preserved exactly as stored, without inventing missing metrics or training values. Newly generated model outputs and scores belong below the ignored `results/runs/` directory.
