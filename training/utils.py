import os

# On Apple Silicon, run any op that MPS doesn't support yet on the CPU instead of crashing.
# This must be set before torch is imported, so import model.py before torch in your scripts
# (or export PYTORCH_ENABLE_MPS_FALLBACK=1 in your shell).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import torch


def get_device():
    """Pick the best available device: NVIDIA GPU (cuda) > Apple Silicon GPU (mps) > cpu."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
