# Transfer Learning On Cell Segmentation Datasets

This project investigates the performance of the U-Net segmentation model on the LIVECell dataset. A U-Net model with a pre-trained ResNet34 encoder will be finetuned on phase-contrast microscopy images. The decoder will be trained to predict a pixel-level mask to distinguish cells from the background. 

Different models will be trained on subsets of the data, ranging from round microglia cells like BV-2 to more irregularly-shaped cells like A172. They will all be assessed on the same test set containing all cell types to assess generalizability. 

## To Run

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

