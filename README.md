# Transfer Learning On Cell Segmentation Datasets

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

