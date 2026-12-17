import tifffile
import numpy as np
import torch
from PIL import Image, ImageSequence


def get_device():
    """Pick the best available device: NVIDIA GPU (cuda) > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_volume_pil(path) -> np.ndarray:
    """
    Load a volume from a file.

    Args:
        path (str): Path to the file.
    """

    with Image.open(path) as img:
        volume = np.stack(
            [np.asarray(page) for page in ImageSequence.Iterator(img)], axis=0
        )
    return volume


def load_volume(path) -> np.ndarray:
    """
    Load a multi-page TIFF volume as a (D, H, W) array.

    Args:
        path (str): Path to the file.
    """
    volume = tifffile.imread(path)
    if volume.ndim != 3:
        raise ValueError(f"Expected a 3D volume, got shape {volume.shape} for {path}")
    return volume
