"""Pad LIVECell images and masks ahead of time so U-Net can use them directly.

The ResNet-34 encoder downsamples by 32, so height and width must be multiples
of 32 (704x520 becomes 704x544). Originals are left untouched. Padded copies go
to data/processed/{images,masks}/<split>/*.png, along with a manifest.csv whose
paths are relative to data/.

Run prepare_masks.py first.

Usage:
    python scripts/pre-process.py
"""

import csv
import math
from pathlib import Path

from PIL import Image, ImageOps
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "processed"

IMAGE_FILL = 128  # LIVECell's gray background, to avoid a hard black edge
MASK_FILL = 0     # padding is background


def pad_to_multiple(img: Image.Image, multiple: int = 32, fill: int = 0) -> Image.Image:
    """Pads the right and bottom edges of a PIL image so width and height are divisible by `multiple`."""
    w, h = img.size
    target_w = math.ceil(w / multiple) * multiple
    target_h = math.ceil(h / multiple) * multiple

    pad_right = target_w - w
    pad_bottom = target_h - h

    # border tuple format in ImageOps.expand is (left, top, right, bottom)
    return ImageOps.expand(img, border=(0, 0, pad_right, pad_bottom), fill=fill)


def main():
    manifest = DATA_DIR / "masks" / "manifest.csv"
    if not manifest.exists():
        raise SystemExit(f"{manifest} not found. Run scripts/prepare_masks.py first.")
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))

    for row in tqdm(rows):
        for kind, fill in (("image", IMAGE_FILL), ("mask", MASK_FILL)):
            src = DATA_DIR / row[kind]
            dst = OUT_DIR / f"{kind}s" / row["split"] / f"{src.stem}.png"
            dst.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as img:
                pad_to_multiple(img, multiple=32, fill=fill).save(dst)
            row[kind] = dst.relative_to(DATA_DIR).as_posix()

    with open(OUT_DIR / "manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} image/mask pairs to {OUT_DIR}")


if __name__ == "__main__":
    main()
