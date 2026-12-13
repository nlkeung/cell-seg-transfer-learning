"""Building the U-Net and freezing or unfreezing its encoder.

This file only controls which weights are trainable (requires_grad).
Train vs. eval mode is set in train.py, since it is reset every epoch.
"""

import segmentation_models_pytorch as smp
import torch


def build_model(encoder="resnet34", ckpt_path=None, device="cpu"):
    """U-Net with ImageNet encoder weights. Outputs one logit per pixel: (B, 1, H, W)."""
    model = smp.Unet(encoder_name=encoder, encoder_weights="imagenet",
                     in_channels=3, classes=1)
    if ckpt_path is not None:
        model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    return model.to(device)


def freeze_encoder(model):
    for param in model.encoder.parameters():
        param.requires_grad = False


def unfreeze_encoder(model):
    for param in model.encoder.parameters():
        param.requires_grad = True


def encoder_is_frozen(model):
    return not any(param.requires_grad for param in model.encoder.parameters())


def count_trainable(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
