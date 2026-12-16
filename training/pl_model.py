import pytorch_lightning as pl
import torch
from monai.inferers import sliding_window_inference

from vesuvius.losses import DeepSupervisionLoss, DiceBCELoss, dice_stats
from vesuvius.model import UNet3D


class LitUNet3D(pl.LightningModule):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        deep_supervision: bool = True,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-5,
        patch_size: tuple[int, int, int] = (192, 192, 192),
        sw_batch_size: int = 1,
        sw_overlap: float = 0.5,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.model = UNet3D(
            in_channels=in_channels,
            num_classes=num_classes,
            deep_supervision=deep_supervision,
        )
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        # running sums, reset at the end of every epoch
        self.train_losses = []
        self.val_losses = []

        # initialize the loss function
        self.loss_fn = (
            DeepSupervisionLoss(DiceBCELoss()) if deep_supervision else DiceBCELoss()
        )
        self.patch_size = patch_size
        self.sw_batch_size = sw_batch_size
        self.sw_overlap = sw_overlap
        self.val_dice_sums = torch.zeros(3)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_idx):
        x, y = batch["image"], batch["mask"]  # (BS, 1, D, H, W), labels(0,1,2)
        logits = self(x)
        loss = self.loss_fn(logits, y)
        self.train_losses.append(loss.detach())
        self.log("train/loss_step", loss, prog_bar=True, batch_size=x.shape[0])
        return loss

    def on_train_epoch_end(self):
        epoch_loss = torch.stack(self.train_losses).mean()
        self.log("train/loss_epoch", epoch_loss, prog_bar=True)
        self.train_losses.clear()

    def validation_step(self, batch, batch_idx):
        image, mask = batch["image"], batch["mask"]  # (1, 1, D, H, W), labels(0,1,2)

        # use sliding window inference for whole image prediction (batch size = 1, so no need to split into smaller batches)
        logits = sliding_window_inference(
            inputs=image,
            roi_size=self.patch_size,  # e.g. (192, 192, 192)
            sw_batch_size=self.sw_batch_size,
            predictor=self.model,  # eval mode -> returns one full-res tensor
            overlap=self.sw_overlap,  # MONAI default is 0.25; 0.5 is the nnU-Net choice
            mode="gaussian",  # default is "constant" (plain average)
            sigma_scale=0.125,  # 1/8 of the patch size, as nnU-Net
            padding_mode="constant",
            cval=0.0,  # pad value; 0 = mean after your z-score normalisation
        ).float()
        loss = self.loss_fn(logits, mask)

        self.val_losses.append(loss.detach())
        inter, pred_sum, target_sum = dice_stats(logits, mask)
        self.val_dice_sums += torch.stack([inter, pred_sum, target_sum]).cpu()
        return loss

    def on_validation_epoch_end(self):
        if not self.val_losses:
            return
        inter, pred_sum, target_sum = self.val_dice_sums
        dice = (
            (2 * inter / (pred_sum + target_sum))
            if (pred_sum + target_sum) > 0
            else torch.tensor(1.0)
        )

        self.log("val/loss", torch.stack(self.val_losses).mean(), prog_bar=True)
        self.log("val/dice", dice, prog_bar=True)

        self.val_losses.clear()
        self.val_dice_sums.zero_()

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
        )
        # Reduce the LR when val/dice hasn't improved for 15 validation runs in a row
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.25, patience=15, min_lr=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/dice",  # metric the scheduler watches (logged in on_validation_epoch_end)
                "interval": "epoch",
                "frequency": 1,  # keep equal to check_val_every_n_epoch if you change that
            },
        }
