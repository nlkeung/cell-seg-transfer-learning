"""Changing the model's weights: one epoch of training, and a full training stage."""

import time

import torch
from tqdm import tqdm

from src.eval import crop, evaluate
from src.model import count_trainable, encoder_is_frozen
from src.utils import save_json


def train_one_epoch(model, data_loader, loss_fn, optimizer, device):
    model.train()
    # Always set encoder to eval mode
    # Keep BatchNorm statistics from ImageNet (prevents sudden increase in loss)
    model.encoder.eval()

    running_loss = 0.0
    samples_seen = 0

    for imgs, masks in tqdm(data_loader, leave=False):
        imgs = imgs.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        # Reset grad
        optimizer.zero_grad(set_to_none=True)
        # Forward pass
        logits = model(imgs)
        loss = loss_fn(crop(logits), crop(masks))
        # Backpropagation
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * imgs.size(0)
        samples_seen += imgs.size(0)

    return running_loss / samples_seen  # average pixel-wise loss


def fit(model, train_loader, val_loader, loss_fn, optimizer, device, epochs, run_dir, stage):
    """Train for `epochs`, keeping the checkpoint with the lowest val loss.

    Saves run_dir/best_ckpt_{stage}.pt and run_dir/history_{stage}.json (after every epoch).
    Returns the history and the checkpoint path.
    """
    history = {"epochs": [], "train_loss": [], "val_loss": [],
               "val_dice": [], "val_iou": [], "seconds": []}
    history["trainable_params"], history["total_params"] = count_trainable(model)
    best_val_loss = float("inf")
    ckpt_path = run_dir / f"best_ckpt_{stage}.pt"

    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val = evaluate(model, val_loader, loss_fn, device)
        seconds = time.time() - start

        history["epochs"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val["loss"])
        history["val_dice"].append(val["dice"])
        history["val_iou"].append(val["iou"])
        history["seconds"].append(seconds)
        save_json(history, run_dir / f"history_{stage}.json")

        if val["loss"] < best_val_loss:
            best_val_loss = val["loss"]
            history["best_epoch"] = epoch
            history["best_val_loss"] = val["loss"]
            history["best_val_dice"] = val["dice"]
            history["best_val_iou"] = val["iou"]
            torch.save(model.state_dict(), ckpt_path)

        print(f"[{stage}] Epoch {epoch}/{epochs}  train loss {train_loss:.4f}  "
              f"val loss {val['loss']:.4f}  dice {val['dice']:.4f}  "
              f"iou {val['iou']:.4f}  ({seconds:.0f}s)")

    save_json(history, run_dir / f"history_{stage}.json")
    print(f"[{stage}] Best val loss {best_val_loss:.4f} at epoch {history['best_epoch']}")
    return history, ckpt_path
