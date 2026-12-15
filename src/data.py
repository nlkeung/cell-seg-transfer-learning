"""Loading the manifest, selecting rows, and building Datasets and DataLoaders."""

import csv
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Repository root, found from this file's location, so it works from any working directory
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "processed" / "manifest.csv"

ORIG_HEIGHT = 520  # rows below this are padding


def load_manifest(manifest_path=MANIFEST_PATH):
    with open(manifest_path, newline="") as f:
        return list(csv.DictReader(f))


def filter_cell_types(rows, include=None, exclude=None):
    if include is not None:
        rows = [r for r in rows if r["cell_type"] in include]
    if exclude is not None:
        rows = [r for r in rows if r["cell_type"] not in exclude]
    return rows


def get_split(rows, split):
    return [r for r in rows if r["split"] == split]


class LiveCell(Dataset):
    """Padded LIVECell images and binary masks, listed by rows of the manifest.

    Manifest paths are relative to data_dir.
    """

    def __init__(self, rows, augment=False, data_dir=DATA_DIR):
        self.rows = rows
        self.augment = augment
        self.data_dir = Path(data_dir)
        self.to_tensor = transforms.ToTensor()  # scales 0-255 to 0-1
        # ImageNet mean and std, to match the pretrained encoder
        self.normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                              std=[0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        img = Image.open(self.data_dir / row["image"]).convert("RGB")
        mask = Image.open(self.data_dir / row["mask"])

        img = self.normalize(self.to_tensor(img))  # (3, 544, 704)
        mask = self.to_tensor(mask)                # (1, 544, 704), values 0 or 1

        # Note: a flip moves the bottom padding (vflip) or is harmless (hflip). Only hflip here
        if self.augment:
            if random.random() < 0.5:
                img = transforms.functional.hflip(img)
                mask = transforms.functional.hflip(mask)
            if random.random() < 0.5:
                # Flip original image, keep padding
                img[:, :ORIG_HEIGHT, :] = transforms.functional.vflip(img[:, :ORIG_HEIGHT, :])
                mask[:, :ORIG_HEIGHT, :] = transforms.functional.vflip(mask[:, :ORIG_HEIGHT, :])

        return img, mask


def make_loader(rows, batch_size, num_workers=0, shuffle=False, augment=False):
    return DataLoader(LiveCell(rows, augment=augment), 
                      batch_size=batch_size,
                      shuffle=shuffle, 
                      num_workers=num_workers,
                      pin_memory=num_workers > 0)
