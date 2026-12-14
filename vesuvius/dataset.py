import random
from pathlib import Path

import monai
import numpy as np
import torch
from monai.transforms import (
    Compose,
    Rand3DElasticd,
    RandAffined,
    RandGaussianSmoothd,
    RandSimulateLowResolutiond,
)
from torch.utils.data import Dataset

from .utils import load_volume

monai.data.set_track_meta(False)  # return plain tensors (faster, no metadata)

IGNORE_LABEL = 2


class VesuviusDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        mode="train",
        patch_size=128,
        samples_per_volume=8,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.mode = mode
        self.patch_size = (
            (patch_size,) * 3 if isinstance(patch_size, int) else tuple(patch_size)
        )
        self.samples_per_volume = samples_per_volume
        self.augment = self.mode == "train"

        if not self.image_dir.is_dir() or not self.mask_dir.is_dir():
            raise FileNotFoundError(
                f"Missing image or mask directory: {image_dir}, {mask_dir}"
            )
        if len(self.patch_size) != 3 or not all(
            isinstance(x, int) for x in self.patch_size
        ):
            raise ValueError("patch_size must be an int or a tuple of 3 ints.")
        if self.mode not in ["train", "val"]:
            raise ValueError("mode must be 'train' or 'val'.")
        if self.samples_per_volume < 1:
            raise ValueError("samples_per_volume must be >= 1.")

        images = {p.stem: p for p in self.image_dir.glob("*.tif")}
        masks = {p.stem: p for p in self.mask_dir.glob("*.tif")}
        self.pairs = [(images[k], masks[k]) for k in sorted(images)]
        if not self.pairs:
            raise RuntimeError(f"No TIFF pairs found in {self.image_dir}")

        if self.augment:
            self.monai_aug = Compose(
                [
                    # small rotations (±15° per axis) and scaling (0.85–1.15x), same for image and mask
                    RandAffined(
                        keys=["image", "mask"],
                        prob=0.2,
                        rotate_range=(np.deg2rad(15),) * 3,
                        scale_range=(0.15,) * 3,
                        mode=("bilinear", "nearest"),
                        padding_mode=("border", "zeros"),
                    ),
                    # light elastic deformation
                    Rand3DElasticd(
                        keys=["image", "mask"],
                        prob=0.1,
                        sigma_range=(5, 8),
                        magnitude_range=(50, 150),
                        mode=("bilinear", "nearest"),
                        padding_mode=("border", "zeros"),
                    ),
                    # Gaussian blur (image only)
                    RandGaussianSmoothd(
                        keys="image",
                        prob=0.2,
                        sigma_x=(0.5, 1.0),
                        sigma_y=(0.5, 1.0),
                        sigma_z=(0.5, 1.0),
                    ),
                    # simulated low resolution: downsample to 50–100% and back up (image only)
                    RandSimulateLowResolutiond(
                        keys="image", prob=0.10, zoom_range=(0.5, 1.0)
                    ),
                ]
            )

    def __len__(self):
        return (
            len(self.pairs) * self.samples_per_volume
            if self.mode == "train"
            else len(self.pairs)
        )

    def __getitem__(self, idx):
        volume_index = idx // self.samples_per_volume if self.mode == "train" else idx
        image_path, mask_path = self.pairs[volume_index]

        image = load_volume(image_path)
        mask = load_volume(mask_path)
        if image.shape != mask.shape:
            raise ValueError(
                f"Shape mismatch for {image_path.name}: {image.shape} vs {mask.shape}"
            )

        mean, std = image.mean(), image.std()  # per-volume statistics (whole volume)

        if self.mode == "train":
            # Randomly sample a patch from the volume
            z, y, x = image.shape
            pz, py, px = self.patch_size
            if z < pz or y < py or x < px:
                raise ValueError(
                    f"Volume {image_path.name} is smaller than the patch size {self.patch_size}."
                )

            for _ in range(10):  # re-draw if the patch is mostly unlabeled
                z_start = random.randint(0, z - pz)
                y_start = random.randint(0, y - py)
                x_start = random.randint(0, x - px)
                mask_patch = mask[
                    z_start : z_start + pz,
                    y_start : y_start + py,
                    x_start : x_start + px,
                ]
                if (mask_patch != IGNORE_LABEL).mean() >= 0.1:  # at least 10% labeled
                    break
            image_patch = image[
                z_start : z_start + pz, y_start : y_start + py, x_start : x_start + px
            ]
            image_patch = (image_patch.astype(np.float32) - mean) / (std + 1e-8)
            mask_patch = np.array(mask_patch, dtype=np.uint8)

            if self.augment:
                # one seed per sample from Python's `random`, which PyTorch seeds differently
                # in every DataLoader worker; otherwise all workers repeat the same augmentations
                self.monai_aug.set_random_state(seed=random.getrandbits(32))
                # mask + 1: anything moved in from outside the patch becomes 0 -> set to ignore
                data = self.monai_aug(
                    {
                        "image": image_patch[None].astype(np.float32),
                        "mask": (mask_patch[None] + 1).astype(np.float32),
                    }
                )
                image_patch = np.asarray(data["image"][0], dtype=np.float32)
                m = np.asarray(data["mask"][0]).round().astype(np.int16) - 1
                m[m < 0] = IGNORE_LABEL
                mask_patch = m.astype(np.uint8)

                for axis in range(3):
                    if random.random() < 0.5:
                        image_patch = np.flip(image_patch, axis=axis)
                        mask_patch = np.flip(mask_patch, axis=axis)
                if random.random() < 0.25:  # brightness / contrast
                    contrast = random.uniform(0.9, 1.1)
                    brightness = random.uniform(-0.1, 0.1)
                    image_patch = image_patch * contrast + brightness

                if random.random() < 0.10:  # gaussian noise
                    noise_std = random.uniform(0.0, 0.1)
                    noise = np.random.normal(
                        0.0, noise_std, size=image_patch.shape
                    ).astype(np.float32)
                    image_patch = image_patch + noise

        else:  # validation mode: return the full volume
            image_patch = (image.astype(np.float32) - mean) / (std + 1e-8)
            mask_patch = np.array(mask, dtype=np.uint8)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image_patch))
            .float()
            .unsqueeze(0),
            "mask": torch.from_numpy(np.ascontiguousarray(mask_patch))
            .long()
            .unsqueeze(0),
            "volume_id": image_path.stem,
        }


if __name__ == "__main__":
    train_ds = VesuviusDataset(
        image_dir="/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection/model_training_data/train/images",
        mask_dir="/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection/model_training_data/train/masks",
        mode="train",
        patch_size=(192, 192, 192),
        samples_per_volume=8,
    )
    val_ds = VesuviusDataset(
        image_dir="/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection/model_training_data/val/images",
        mask_dir="/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection/model_training_data/val/masks",
        mode="val",
    )
    print("Train patch:", train_ds[0]["image"].shape)
    print("Full validation volume:", val_ds[0]["image"].shape)
