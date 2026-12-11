import torch
from torch import nn
import torch.nn.functional as F

IGNORE_LABEL = 2


def split_label(label):
    """label (0/1/2) -> (target 0/1 float, valid 0/1 float)."""
    valid = (label != IGNORE_LABEL).float()
    target = (label == 1).float()
    return target, valid


class DiceLoss(nn.Module):
    """Soft Dice over the whole batch ("batch Dice"), counting labeled voxels only."""

    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, logits, label):
        target, valid = split_label(label)
        probs = torch.sigmoid(logits) * valid
        intersection = (probs * target).sum()
        denominator = probs.sum() + target.sum()
        return 1 - (2 * intersection + self.smooth) / (denominator + self.smooth)


class DiceBCELoss(nn.Module):
    """Binary cross-entropy + soft Dice, unlabeled voxels excluded from both."""

    def __init__(self, bce_weight=1.0, dice_weight=1.0):
        super().__init__()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight

    def forward(self, logits, label):
        target, valid = split_label(label)
        bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
        bce = (bce * valid).sum() / valid.sum().clamp(min=1)
        return self.bce_weight * bce + self.dice_weight * self.dice(logits, label)
