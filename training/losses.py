import torch
import torch.nn.functional as F
from torch import nn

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

    def __init__(self, bce_weight=1.0, dice_weight=1.0, label_smoothing=0.05):
        super().__init__()
        self.dice = DiceLoss()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.label_smoothing = label_smoothing

    def forward(self, logits, label):
        target, valid = split_label(label)
        bce_target = target
        if self.training and self.label_smoothing > 0:
            # 1 -> 1 - eps/2, 0 -> eps/2 (BCE only; Dice keeps hard targets)
            bce_target = (
                target * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
            )

        bce = F.binary_cross_entropy_with_logits(logits, bce_target, reduction="none")
        bce = (bce * valid).sum() / valid.sum().clamp(min=1)
        return self.bce_weight * bce + self.dice_weight * self.dice(logits, label)


def resize_label(label, size):
    """
    Shrink a label volume (B, 1, D, H, W) to size = (d, h, w).
    mode="nearest" picks existing voxels instead of blending them, so the values stay 0 / 1 / 2.
    """
    if tuple(label.shape[2:]) == tuple(size):
        return label
    return F.interpolate(label.float(), size=tuple(size), mode="nearest")


class DeepSupervisionLoss(nn.Module):
    """Weighted sum of losses at multiple resolutions, for deep supervision."""

    def __init__(self, base_loss, weights=(1.0, 0.5, 0.25, 0.125)):
        super().__init__()
        self.base_loss = base_loss
        # weights for each output, normalized to sum to 1
        self.weights = torch.tensor(weights, dtype=torch.float32)
        self.weights /= self.weights.sum()

    def forward(self, logits, label):
        # In eval mode the model may return only the full-resolution tensor.
        if isinstance(logits, torch.Tensor):
            return self.base_loss(logits, label)

        if len(logits) != len(self.weights):
            raise ValueError(
                f"Model returned {len(logits)} outputs, but "
                f"{len(self.weights)} weights were provided."
            )
        total_loss = 0.0
        for weight, output in zip(self.weights, logits):
            small_label = resize_label(label, output.shape[2:])
            total_loss = total_loss + weight * self.base_loss(output, small_label)
        return total_loss


@torch.no_grad()
def dice_stats(logits, label, threshold=0.5):
    target, valid = split_label(label)
    pred = (
        torch.sigmoid(logits.float()) > threshold
    ).float() * valid  # ignore voxels excluded
    return (pred * target).sum(), pred.sum(), target.sum()


if __name__ == "__main__":
    # test the loss functions
    deep_supervision_loss = DeepSupervisionLoss(DiceBCELoss())
    logits = torch.randn(2, 1, 64, 64, 64)
    label = torch.randint(0, 3, (2, 1, 64, 64, 64))
    loss = deep_supervision_loss(logits, label)
    print("loss:", loss.item())
