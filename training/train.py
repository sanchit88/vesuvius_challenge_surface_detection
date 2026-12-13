import argparse
import os

from datetime import datetime

os.environ.setdefault(
    "PYTORCH_ENABLE_MPS_FALLBACK", "1"
)  # must be set before importing torch

import pytorch_lightning as pl
import torch
from dataset import VesuviusDataset
from pl_model import LitUNet3D
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from torch.utils.data import DataLoader


def build_loaders(args):
    # Create datasets
    train_dataset = VesuviusDataset(
        image_dir=args.train_images,
        mask_dir=args.train_masks,
        mode="train",
        patch_size=args.patch_size,
        samples_per_volume=args.samples_per_volume,
    )
    val_dataset = VesuviusDataset(
        image_dir=args.val_images,
        mask_dir=args.val_masks,
        mode="val",
    )

    print(
        f"train: {len(train_dataset.pairs)} volumes x {args.samples_per_volume} patches/epoch | "
        f"val: {len(val_dataset.pairs)} whole volumes"
    )

    workers = args.num_workers
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )

    # validation volumes differ in size (256^3, 320^3, 384^3) -> one volume per batch
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=min(workers, 2),
        persistent_workers=workers > 0,
        pin_memory=torch.cuda.is_available(),
    )
    return train_loader, val_loader


def main():
    parser = argparse.ArgumentParser(description="Train a 3D U-Net model.")
    parser.add_argument(
        "--train_images",
        type=str,
        required=True,
        help="Path to the training images directory.",
    )
    parser.add_argument(
        "--train_masks",
        type=str,
        required=True,
        help="Path to the training masks directory.",
    )
    parser.add_argument(
        "--val_images",
        type=str,
        required=True,
        help="Path to the validation images directory.",
    )
    parser.add_argument(
        "--val_masks",
        type=str,
        required=True,
        help="Path to the validation masks directory.",
    )
    parser.add_argument(
        "--ckpt_dir",
        type=str,
        default="./trained_checkpoints",
        help="Checkpoint directory for saving model checkpoints.",
    )
    parser.add_argument(
        "--project_name",
        type=str,
        default="vesuvius-challenge-surface-detection",
        help="Name of the project for logging purposes.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for training.",
    )
    parser.add_argument(
        "--max_epochs", type=int, default=300, help="Maximum number of epochs to train."
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=3e-4,
        help="Learning rate for the optimizer.",
    )
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=1e-5,
        help="Weight decay for the optimizer.",
    )
    parser.add_argument(
        "--patch_size",
        type=int,
        nargs=3,
        default=(192, 192, 192),
        help="Patch size for training.",
    )
    parser.add_argument(
        "--samples_per_volume",
        type=int,
        default=8,
        help="Number of samples per volume for training.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Number of epochs to wait for improvement before early stopping.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=12,
        help="Number of workers for data loading.",
    )
    parser.add_argument(
        "--deep_supervision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Deep supervision on the 1/2, 1/4, 1/8 decoder outputs "
        "(on by default; turn off with --no-deep_supervision).",
    )
    parser.add_argument(
        "--sw_batch_size",
        type=int,
        default=1,
        help="Batch size for sliding window inference.",
    )
    parser.add_argument(
        "--sw_overlap",
        type=float,
        default=0.5,
        help="Overlap for sliding window inference.",
    )
    args = parser.parse_args()

    # TODO: make seed configurable via command line argument
    pl.seed_everything(42)

    # Create data loaders for training and validation
    train_loader, val_loader = build_loaders(args)

    # Setup WandbLogger
    logger = pl.loggers.WandbLogger(
        project=args.project_name,
        name=None,
        save_dir=args.ckpt_dir,
        offline=(
            "WANDB_MODE" in os.environ and os.environ["WANDB_MODE"] == "dryrun"
        ),  # may be to False?
        log_model=False,  # log model checkpoints to wandb
    )

    # run start time, e.g. 20261213-1850 (no ":" so it's a safe filename)
    run_time = datetime.now().strftime("%Y%m%d-%H%M")

    # keep only the single best model (lowest validation loss) on disk
    checkpoint = ModelCheckpoint(
        dirpath=args.ckpt_dir,
        filename=f"best-{run_time}-epoch{{epoch:03d}}-val_loss{{val/loss:.4f}}",
        monitor="val/loss",
        auto_insert_metric_name=False,
        mode="min",
        save_top_k=1,
        save_last=False,
    )

    # stop when val/loss hasn't improved (by at least min_delta) for `patience` epochs in a row
    early_stopping = EarlyStopping(
        monitor="val/loss",
        mode="min",
        patience=args.patience,
        verbose=True,
    )

    # mixed precision on CUDA only: bf16 on A100/H100 (no loss scaling needed), fp16 on older GPUs
    if torch.cuda.is_available():
        precision = "bf16-mixed" if torch.cuda.is_bf16_supported() else "16-mixed"
        torch.backends.cudnn.benchmark = (
            True  # fixed patch size -> let cuDNN pick fastest kernels
        )
    else:
        precision = "32"

    trainer = pl.Trainer(
        logger=logger,
        accelerator="auto",
        devices=1,
        precision=precision,
        callbacks=[checkpoint, early_stopping],
        min_epochs=2,
        max_epochs=args.max_epochs,
        default_root_dir=args.ckpt_dir,
    )

    patch_size = (
        (args.patch_size,) * 3
        if isinstance(args.patch_size, int)
        else tuple(args.patch_size)
    )

    # Initialize the model
    model = LitUNet3D(
        in_channels=1,
        num_classes=1,
        learning_rate=args.learning_rate,
        deep_supervision=args.deep_supervision,
        weight_decay=args.weight_decay,
        patch_size=patch_size,
        sw_batch_size=args.sw_batch_size,  # sliding window inference batch size (1 is fine for validation)
        sw_overlap=args.sw_overlap,  # sliding window inference overlap (0.5 is fine for validation)
    )

    trainer.fit(model, train_loader, val_loader)

    if early_stopping.stopped_epoch > 0:
        print(f"early stopping at epoch {early_stopping.stopped_epoch}")
    print(
        f"best checkpoint: {checkpoint.best_model_path} (val/loss {checkpoint.best_model_score:.4f})"
    )
    print("Run finished.")


if __name__ == "__main__":
    main()
