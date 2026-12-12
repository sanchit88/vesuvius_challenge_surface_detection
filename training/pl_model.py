import pytorch_lightning as pl
import torch
from losses import DeepSupervisionLoss, DiceBCELoss, dice_stats
from model import UNet3D


class LitUNet3D(pl.LightningModule):
    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1,
        deep_supervision: bool = True,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-5,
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
        image, mask = batch["image"], batch["mask"]
        logits = self(image)  # eval mode -> full-res logits only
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
        # halve the LR when val/loss hasn't improved for 5 validation runs in a row
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5, min_lr=1e-6
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val/loss",  # metric the scheduler watches (logged in on_validation_epoch_end)
                "interval": "epoch",
                "frequency": 1,  # keep equal to check_val_every_n_epoch if you change that
            },
        }
