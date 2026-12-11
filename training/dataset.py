import random
from pathlib import Path

from cv2 import transform
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from utils import load_volume


IGNORE_LABEL = 2


class VesuviusDataset(Dataset):
    def __init__(
            self, 
            image_dir,
            mask_dir,
            root_dir,
            mode="train", 
            patch_size=128, 
            samples_per_volume=8,
            seed: int = 42,
        ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.root_dir = Path(root_dir)
        self.mode = mode
        self.patch_size = (patch_size,) * 3 if isinstance(patch_size, int) else tuple(patch_size)
        self.samples_per_volume = samples_per_volume
        self.seed = seed

        image_dir, mask_dir = Path(image_dir), Path(mask_dir)
        if not image_dir.is_dir() or not mask_dir.is_dir():
            raise FileNotFoundError(f"Missing image or mask directory: {image_dir}, {mask_dir}")
        if len(self.patch_size) != 3 or not all(isinstance(x, int) for x in self.patch_size):
            raise ValueError("patch_size must be an int or a tuple of 3 ints.")
        if self.mode not in ["train", "val"]:
            raise ValueError("mode must be 'train' or 'val'.")
        if self.samples_per_volume < 1:
            raise ValueError("samples_per_volume must be >= 1.")

        images = {p.stem: p for p in image_dir.glob("*.tiff")}
        masks = {p.stem: p for p in mask_dir.glob("*.tiff")}
        self.pairs = [(images[k], masks[k]) for k in sorted(images)]
        if not self.pairs:
            raise RuntimeError(f"No TIFF pairs found in {image_dir}")

    def __len__(self):
        return len(self.pairs) * self.samples_per_volume if self.mode == "train" else len(self.pairs)

    def __getitem__(self, idx):
        volume_index = idx // self.samples_per_volume if self.mode == "train" else idx
        image_path, mask_path = self.pairs[volume_index]

        image = load_volume(image_path)
        mask = load_volume(mask_path)
        if image.shape != mask.shape:
            raise ValueError(f"Shape mismatch for {image_path.name}: {image.shape} vs {mask.shape}")

        if self.mode == "train":
            # Randomly sample a patch from the volume
            z, y, x = image.shape
            pz, py, px = self.patch_size
            if z < pz or y < py or x < px:
                raise ValueError(f"Volume {image_path.name} is smaller than the patch size {self.patch_size}.")

            for _ in range(10):                               # re-draw if the patch is mostly unlabeled
                z_start = random.randint(0, z - pz)
                y_start = random.randint(0, y - py)
                x_start = random.randint(0, x - px)
                mask_patch = mask[z_start:z_start + pz, y_start:y_start + py, x_start:x_start + px]
                if (mask_patch != 2).mean() >= 0.1:           # at least 10% labeled
                    break
            # TODO: implement normalization of image_patch to [0, 1] range
            image_patch = image[z_start:z_start + pz, y_start:y_start + py, x_start:x_start + px]
            mask_patch = np.array(mask_patch, dtype=np.uint8) 

            if self.augment:
                for axis in range(3):
                    if random.random() < 0.5:
                        image_patch = np.flip(image_patch, axis=axis)
                        mask_patch = np.flip(mask_patch, axis=axis)
                    if random.random() < 0.3:                                # brightness / contrast
            image = image * random.uniform(0.9, 1.1) + random.uniform(-0.1, 0.1)
        if random.random() < 0.15:                               # gaussian noise
            image = image + torch.randn_like(image) * random.uniform(0.0, 0.1)

        # Validation returns the complete volume; no crop is applied.
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image_patch)).float().unsqueeze(0),
            "mask": torch.from_numpy(np.ascontiguousarray(mask_patch.astype(np.int64))).long().unsqueeze(0),
            "volume_id": image_path.stem,
        }

if __name__ == "__main__":
    train_ds = VesuviusDataset(
        "dataset/train/images", "dataset/train/masks",
        mode="train", patch_size=(128, 192, 192), samples_per_volume=8,
    )
    val_ds = VesuviusDataset(
        "dataset/val/images", "dataset/val/masks", mode="val",
    )
    print("Train patch:", train_ds[0]["image"].shape)
    print("Full validation volume:", val_ds[0]["image"].shape)