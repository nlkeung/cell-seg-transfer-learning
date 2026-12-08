# Transfer Learning On Cell Segmentation Datasets

# To Run
## Load Data
1. Download LIVECell data. See [https://sartorius-research.github.io/LIVECell/](https://sartorius-research.github.io/LIVECell/) for more information, findign other annotations, or downloading their original models.
```
scripts/download_data.sh
```

2. Generate binary masks using the COCO-formatted annotation data (`livecell_coco_{split}.json`).
```
python scripts/prepare_masks.py
```

3. Pre-process images and masks (add padding for encoder)
```
python scripts/pre_process.py
```
