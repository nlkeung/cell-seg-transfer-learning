import torch.nn as nn
import segmentation_models_pytorch as smp

class BCEDiceWithLogitsLoss(nn.Module):
    """Combines BCE loss with soft Dice loss.
    Both losses expect logits and apply the sigmoid function internally.

    By default, the BCE loss and Dice loss are equally weighted
    """

    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()

        self.bce = nn.BCEWithLogitsLoss(reduction="mean")
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)
        
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, targets):
        return (self.bce_weight * self.bce(logits, targets) + 
                self.dice_weight * self.dice(logits, targets))

class BCELovaszWithLogitsLoss(nn.Module):
    """Combines BCE with Lovasz loss.
    
    Lovasz is calculated per-image, unlike for Dice.
    """

    def __init__(self, bce_weight=0.5, lovasz_weight=0.5):
            super().__init__()
    
            self.bce = nn.BCEWithLogitsLoss(reduction="mean")
            self.lovasz = smp.losses.LovaszLoss(mode="binary", from_logits=True, per_image=True)
            
            self.bce_weight = bce_weight
            self.lovasz_weight = lovasz_weight
    
    def forward(self, logits, targets):
        return (self.bce_weight * self.bce(logits, targets) + 
                self.lovasz_weight * self.lovasz(logits, targets))
