import os

from tifffile import tifffile

# On Apple Silicon, run any op that MPS doesn't support yet on the CPU instead of crashing.
# This must be set before torch is imported, so import model.py before torch in your scripts
# (or export PYTORCH_ENABLE_MPS_FALLBACK=1 in your shell).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from PIL import Image, ImageSequence


def get_device():
    """Pick the best available device: NVIDIA GPU (cuda) > Apple Silicon GPU (mps) > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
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
