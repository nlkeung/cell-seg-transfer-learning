"""Draw LIVECell instance annotations on a few randomly chosen images.

Usage:
    python scripts/view_masks.py                        # 4 val images
    python scripts/view_masks.py --split train -n 6 --cell-type BV2
"""

import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from PIL import Image
from pycocotools.coco import COCO

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["train", "val", "test"], default="val",
                        help="val is the default because its JSON loads fastest")
    parser.add_argument("-n", "--num-images", type=int, default=4)
    parser.add_argument("--cell-type", help="e.g. A172, BV2, Huh7 (default: any)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "annotations.png")
    args = parser.parse_args()

    coco = COCO(DATA_DIR / f"livecell_coco_{args.split}.json")
    folder = "livecell_test_images" if args.split == "test" else "livecell_train_val_images"

    # Cell type is the filename prefix, e.g. BV2_Phase_B4_1_00d04h00m_2.tif
    images = [im for im in coco.dataset["images"]
              if args.cell_type in (None, im["file_name"].split("_")[0])]
    if not images:
        parser.error(f"no {args.cell_type} images in {args.split}")
    images = random.Random(args.seed).sample(images, min(args.num_images, len(images)))

    # One row per image: original | annotations
    fig, axes = plt.subplots(len(images), 2, figsize=(12, 4.6 * len(images)),
                             squeeze=False, layout="constrained")
    rng = np.random.default_rng(args.seed)
    for (ax_img, ax_ann), im in zip(axes, images):
        pixels = np.array(Image.open(DATA_DIR / "images" / folder / im["file_name"]))
        anns = coco.imgToAnns[im["id"]]
        # Each segmentation is a list of flat [x0, y0, x1, y1, ...] polygons
        polys = [np.reshape(p, (-1, 2)) for a in anns for p in a["segmentation"]]
        colors = plt.cm.hsv(rng.random(len(polys)))

        for ax in (ax_img, ax_ann):
            ax.imshow(pixels, cmap="gray")
            ax.axis("off")
        ax_ann.add_collection(PolyCollection(polys, facecolors=colors, alpha=0.35))
        ax_ann.add_collection(PolyCollection(polys, facecolors="none",
                                             edgecolors=colors, linewidths=0.8))

        height, width = pixels.shape[:2]
        for ax in (ax_img, ax_ann):
            ax.set(xlim=(-0.5, width - 0.5), ylim=(height - 0.5, -0.5))
        ax_img.set_title(im["file_name"], fontsize=10)
        ax_ann.set_title(f"{len(anns)} cells", fontsize=10)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=120)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
