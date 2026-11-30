# Cassava Leaf Disease Classification

**In progress.** A learning and experimentation project for five-class leaf-image classification with PyTorch and a pretrained ResNet18. A first baseline has been run; this is not a finished disease-diagnosis product.

## Current work

1. `notebooks/01_data_preparation.ipynb` checks image IDs and labels, explores imbalance, creates a stratified split, and saves a manifest with checksums.
2. `notebooks/02_pytorch_data_pipeline.ipynb` validates the manifest and builds image transforms, a Dataset, and DataLoaders.
3. `notebooks/03_resnet18_training.ipynb` traces ResNet18 shapes, checks a tiny fixed training batch, trains the classifier then fine-tunes the backbone, and evaluates the selected checkpoint.

The baseline keeps the natural class distribution. Training uses horizontal flips and ImageNet normalization; validation uses deterministic preprocessing. Checkpoint selection prioritizes validation accuracy, with macro F1 as a tie-breaker. The same validation set is used for model selection and reporting, so these numbers are not an independent test estimate.

## Recorded first baseline

The original training notebook's saved output reports **80.51% validation accuracy** and **0.660 macro F1** on 4,280 validation images, compared with a **61.50% majority-class accuracy**. Class-0 recall was 41.47%, so accuracy alone hides weaknesses. The selected checkpoint was epoch 7 of a two-epoch classifier stage and five-epoch fine-tuning stage.

These are historical notebook outputs, not a fresh reproduction or a Kaggle leaderboard score. See [the recorded baseline](results/recorded-baseline.json). Notebook execution outputs and embedded images have been removed from the public copies; the original local notebooks are unchanged.

## Run

Use Python 3.11 or newer. Install a matching PyTorch/torchvision build for your platform, then the remaining packages in `requirements.txt` and Jupyter. The package list is an unpinned starting environment; a tested lock file is still needed.

Obtain the [Kaggle Cassava competition dataset](https://www.kaggle.com/competitions/cassava-leaf-disease-classification) through your own account and follow its access and use terms. Dataset images, labels, credentials, and checkpoints are not included here.

Run the notebooks in order. Locally, open Jupyter **from the repository root** and configure the notebooks' `DATA_DIR_OVERRIDE` if needed. The data folder must contain `train.csv`, `label_num_to_disease_map.json`, and `train_images/`. Notebook 01 writes `outputs/cassava_split/`; reuse that exact manifest in notebooks 02 and 03. On Kaggle, attach the saved split outputs to the later notebooks, or set `SPLIT_DIR_OVERRIDE` to their folder.

Notebook 03 may download ImageNet weights. A GPU is recommended for the full training run. Set `RUN_FULL_TRAINING = False` to inspect the model and tiny-batch check without starting the full seven-epoch run; the tiny-batch check still performs training. Set `IMAGENET_WEIGHTS_PATH` to an existing weights file for offline use.

## Next experiments and limitations

- Compare the existing plain-loss baseline with class-weighted loss using the same split.
- Examine per-class errors, not only total accuracy.
- Test augmentation and resizing choices; stretching images to 224×224 can change their geometry.
- Separate model selection from a final evaluation and record package versions, seeds, and run configuration.
- Reproduce the baseline and compare additional seeds before making stronger performance claims.

This repository contains personal project notebooks. External dataset and pretrained-weight terms remain separate from this source.
