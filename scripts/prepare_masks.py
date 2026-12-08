"""Convert LIVECell instance annotations (COCO polygons) to binary masks.

All cells in an image are merged into one foreground mask, saved as
data/masks/<split>/<image name>.png with 0 = background and 255 = cell.
data/masks/manifest.csv lists every (image, mask) pair with its split and cell
type. Use it to build the datasets.

Two quirks of the LIVECell JSONs are handled here:
  * Some images have two records within a split, annotated independently. Only
    the first is kept, since merging them would inflate the foreground.
  * Some images are in both train and val. They are dropped from train.

Usage:
    python scripts/prepare_masks.py
"""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MASK_DIR = DATA_DIR / "masks"

# val comes before train so that images in both are kept in val
SPLITS = {
    "val": "livecell_train_val_images",
    "test": "livecell_test_images",
    "train": "livecell_train_val_images",
}


def binary_mask(polygons, height, width):
    """Return the union of all polygons as a 0/255 uint8 array."""
    rles = mask_utils.frPyObjects(polygons, height, width)
    return mask_utils.decode(mask_utils.merge(rles)) * np.uint8(255)


def main():
    seen = set()
    rows = []
    for split, folder in SPLITS.items():
        print(f"Loading {split} annotations...")
        with open(DATA_DIR / f"livecell_coco_{split}.json") as f:
            coco = json.load(f)

        polygons = defaultdict(list)
        num_cells = defaultdict(int)
        for ann in coco["annotations"]:
            polygons[ann["image_id"]].extend(ann["segmentation"])
            num_cells[ann["image_id"]] += 1

        out_dir = MASK_DIR / split
        out_dir.mkdir(parents=True, exist_ok=True)
        skipped = 0
        for im in tqdm(coco["images"], desc=split):
            name = im["file_name"]
            if name in seen:
                skipped += 1
                continue
            seen.add(name)

            mask = binary_mask(polygons[im["id"]], im["height"], im["width"])
            mask_path = out_dir / f"{Path(name).stem}.png"
            Image.fromarray(mask).save(mask_path)
            rows.append({
                "split": split,
                "cell_type": name.split("_")[0],
                "image": f"images/{folder}/{name}",  # paths relative to data/
                "mask": mask_path.relative_to(DATA_DIR).as_posix(),
                "num_cells": num_cells[im["id"]],
                "fg_fraction": round(float((mask > 0).mean()), 4),
            })
        print(f"{split}: {len(coco['images']) - skipped} masks, {skipped} duplicates skipped")

    with open(MASK_DIR / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} masks to {MASK_DIR}")


if __name__ == "__main__":
    main()
