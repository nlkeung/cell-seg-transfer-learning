# Transfer Learning On Cell Segmentation Datasets

## Overview

Cell morphology can vary widely. Even cells of the same type can look completely different (see below). With such a wide range of shapes and sizes, can a model trained on only one cell type still predict masks of other cells?

<p align="center">
  <img src="docs/figures/livecell_annotations.png" alt="Livecell annotations" width="600">
</p>

This project investigates the performance of the U-Net segmentation model on the LIVECell dataset. A U-Net model with a ResNet34 encoder pre-trained on ImageNet will be finetuned on phase-contrast microscopy images. The decoder will be trained to predict a pixel-level binary mask to distinguish cells from the background. 

The LIVECell dataset is made of 5,239 phase-contrast images with 1.6 million cells. It has eight cell types, ranging from round microglia cells like BV-2 to more irregularly-shaped cells like A172. In total, nine models were be trained on subsets of the data. One (UNet-All) was trained on all cell types while the other eight are trained only on one cell type. Training each model took between 30 minutes to 2 hours on a Google Cloud Compute VM on an NVIDIA L4. Then, all nine models were assessed on test data, including images of cell types they were not trained on. 

Predictions from UNet-All are shown below. Overall, predictions relatively similar to the true mask. However, it struggles with the finer boundaries between cells, as seen in the clumps of mCF7 cells.

<p align="center">
  <img src="docs/figures/mask_preds.png" alt="UNet-All predictions" width="700">
</p>

Overall, UNet-All performed at least as well as the other eight specialist models, even on their own test sets. Almost all models performed well on A172 cells, but struggled more with BV-2 and SH-SY5Y. UNet-BV2 performed particularly poorly on almost every other cell except BV-2 cells, so it  generalizing poorly. This is also in line with findings in the LIVECell project.

<p align="center">
  <img src="docs/figures/models_Dice_heatmap.png" alt="UNet-All predictions" width="700">
</p>

Along with training with different cell types, this project also compares the performance of UNet-All before and after unfreezing the encoder. Finally, the project compares model performance with of BCE, Dice, and Lovasz losses. In general, finetuning and different training losses show marginal improvements, but more replicate runs are needed. To learn more about the project, see the notebooks included in the repo:
- `01_data_exploration.ipynb`
- `02_training_pipeline.ipynb`
- `03-evaluate_models.ipynb`
- `04-unet-all_demo.ipynb`
- `05-loss_comparisons.ipynb`

A written report on the full project, is included in `docs/final_report.pdf`. 

## To Run

Weights for each model can be loaded in the U-Net model below.

```python
import segmentation_models_python as smp
import torch

CHECKPOINT_PATH = path/to/weights.pt

model = smp.Unet(encoder_name="resnet34", encoder_weights="imagenet",
                     in_channels=3, classes=1)
model = model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
```

However, to run and train these models, you will need to download and pre-process the LIVECell data first.

### Load Data
1. Download LIVECell data. The script creates a directory `data/`, saves images in `data/images/`, and COCO annotation files for each data split.
    
    
    ```
    scripts/download_data.sh
    ```

    See [https://sartorius-research.github.io/LIVECell/](https://sartorius-research.github.io/LIVECell/) for more detailed information, other annotations and splits, and full models. 

2. Generate binary masks using the COCO-formatted annotation data (`livecell_coco_{split}.json`). Masks are saved in `data/masks/`.
    
    ```
    python scripts/prepare_masks.py
    ```

3. Pre-process images and masks. Adds padding to each image and mask, so each dimension is divisible by 32, which is required for U-Net. The results are saved in `data/processed/`

    ```
    python scripts/pre_process.py
    ```

    After padding, the pre-processing script will save the new files in `data/processed/`. It will also generate a `manifest.csv` file with a relative path to each image, mask, its split, and cell type. This file will be used to construct the `LiveCell` dataset object. The headers of the manifest file are listed below.

    ```csv
    split,cell_type,image,mask,num_cells,fg_fraction
    ```

### Notebooks

These notebooks are intended for exploration and demonstration. For reproducible training and evaluation, see the scripts and configuration files described below.

| Notebook | Description |
| -- | -- |
| `01_data_exploration.ipynb`  | Explores the LIVECell dataset, including cell type distributions, image characteristics, etc.                 |
| `02_training_pipeline.ipynb` | Demonstrates the training pipeline, including dataset loading, model initialization, and training.            |
| `03-evaluate_models.ipynb`   | Evaluates the nine trained models and compares their segmentation performance across cell types.              |
| `04-unet-all_demo.ipynb`     | Demonstrates inference using UNet-All, including visual comparisons between predicted and ground-truth masks. |

### Training
You can train your own models as well, using one of the configurations in `configs/` or creating your own. You can then start training using `src/main.py`. 

```python
python -m src.main --config path/to/config.yaml
```

Skipping the config flag will default to `configs/all_cells_bce.yaml`. For a short, 2-epoch test run with a 100-sample dataset, run the command with `--quick`.
