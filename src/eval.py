"""Measuring a model without changing it: validation each epoch, and test metrics."""

import torch
from tqdm import tqdm

from src.data import make_loader

ORIG_HEIGHT = 520  # rows below this are padding


def crop(x):
    """Remove the bottom padding from a (B, 1, H, W) tensor."""
    return x[:, :, :ORIG_HEIGHT, :]


def evaluate(model, data_loader, loss_fn, device):
    """Average loss, plus Dice and IoU counted over all pixels in the loader."""
    model.eval()
    running_loss = 0.0
    samples_seen = 0
    tp, fp, fn = 0, 0, 0  # pixel counts

    with torch.no_grad():
        for imgs, masks in tqdm(data_loader, leave=False):
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            logits = crop(model(imgs))
            masks = crop(masks)
            loss = loss_fn(logits, masks)

            running_loss += loss.item() * imgs.size(0)
            samples_seen += imgs.size(0)

            preds = logits > 0  # same as sigmoid(logits) > 0.5
            targets = masks > 0.5
            tp += (preds & targets).sum().item()
            fp += (preds & ~targets).sum().item()
            fn += (~preds & targets).sum().item()

    dice = 2 * tp / (2 * tp + fp + fn)
    iou = tp / (tp + fp + fn)
    return {"loss": running_loss / samples_seen, "dice": dice, "iou": iou}


def evaluate_test(model, test_rows, loss_fn, device, batch_size, num_workers=0):
    """Overall test metrics, then one dataloader and set of metrics per cell type."""
    results = {}

    results["Overall"] = evaluate(model, make_loader(test_rows, batch_size, num_workers),
                                  loss_fn, device)
    results["Overall"]["n_images"] = len(test_rows)

    for cell_type in sorted({row["cell_type"] for row in test_rows}):
        type_rows = [row for row in test_rows if row["cell_type"] == cell_type]
        results[cell_type] = evaluate(model, make_loader(type_rows, batch_size, num_workers),
                                      loss_fn, device)
        results[cell_type]["n_images"] = len(type_rows)

    return results
