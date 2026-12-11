import torch
from torch import nn


class DiceLoss(nn.Module):
    """Soft Dice loss, computed over the whole batch ("batch Dice").
    Batch Dice stays stable when some patches have no foreground at all."""

    def __init__(self, smooth=1, eps=1e-7):
        super().__init__()
        self.smooth = smooth
        self.eps = eps

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum()
        denominator = probs.sum() + target.sum()
        dice = (2 * intersection + self.smooth) / (denominator + self.smooth + self.eps)
        return 1 - dice


class DiceBCELoss(nn.Module):
    """Binary cross-entropy + soft Dice."""

    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        return self.bce_weight * self.bce(
            logits, target
        ) + self.dice_weight * self.dice(logits, target)
