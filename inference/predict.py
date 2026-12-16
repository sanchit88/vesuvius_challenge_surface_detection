import os

# only for Mac M1/M2 (Apple Silicon) GPUs; must be set before importing torch
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from monai.inferers import sliding_window_inference

from vesuvius.model import UNet3D
from vesuvius.utils import get_device


class VesuviusPredictor:
    def __init__(self, model_checkpoint_path: str, threshold: float = 0.5, tta: bool=False):
        """
        Initialize the VesuviusPredictor with a trained UNet3D model.

        Args:
            model_checkpoint_path (str): Path to the PyTorch Lightning or without it checkpoint file.
        """
        self.device = get_device()
        self.model = self._load_model_from_checkpoint(model_checkpoint_path)
        self.model.to(self.device)
        self.model.eval()
        self.threshold = threshold
        self.tta = tta

    def _load_model_from_pl_checkpoint(self, model_checkpoint_path: str) -> UNet3D:
        """
        Load a UNet3D model from a PyTorch Lightning checkpoint.

        Args:
            model_checkpoint_path (str): Path to the checkpoint file.

        Returns:
            UNet3D: The loaded UNet3D model.
        """
        ckpt = torch.load(model_checkpoint_path, map_location="cpu", weights_only=False)
        hp = ckpt["hyper_parameters"]
        self.patch_size = hp["patch_size"]
        self.sw_batch_size = hp["sw_batch_size"]
        self.sw_overlap = hp["sw_overlap"]
        model = UNet3D(
            in_channels=hp["in_channels"],
            num_classes=hp["num_classes"],
            deep_supervision=hp["deep_supervision"],
        )
        # Remove the "model." prefix from the state_dict keys (added by PyTorch Lightning)
        state = {
            k.removeprefix("model."): v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("model.")
        }
        model.load_state_dict(state)
        return model

    def _load_model_from_checkpoint(self, model_checkpoint_path: str) -> UNet3D:
        """
        Load a UNet3D model from a checkpoint (without PyTorch Lightning).

        Args:
            model_checkpoint_path (str): Path to the checkpoint file.

        Returns:
            UNet3D: The loaded UNet3D model.
        """
        ckpt = torch.load(model_checkpoint_path, map_location="cpu", weights_only=False)

        self.patch_size = (192, 192, 192)
        self.sw_batch_size = 2
        self.sw_overlap = 0.5
        model = UNet3D(
            in_channels=1,
            num_classes=1,
            deep_supervision=True,
        )
        model.load_state_dict(ckpt)
        return model

    def __call__(self, volume: np.ndarray) -> np.ndarray:
        """
        Perform inference using the trained model on the input volume.

        Args:
            volume (np.ndarray): Raw input volume of shape (D, H, W), e.g. uint8.

        Returns:
            np.ndarray: Binary surface mask of shape (D, H, W), uint8 (0 / 1).
        """
        probs = self.predict_proba(volume)
        output = (probs > self.threshold).astype(np.uint8)
        return output

    def _get_flip_sets(self):
        if self.tta:
            return [(), (2,), (3,), (4,)]  # flip around no_flip, D, H, W
        return [()]

    def predict_proba(self, volume: np.ndarray) -> np.ndarray:
        # First normalize the input volume and convert it to a torch tensor
        # float(...) keeps the result float32; NumPy's float64 mean/std would upcast it to float64
        mean, std = float(volume.mean()), float(volume.std())
        input_tensor = (volume.astype(np.float32) - mean) / (std + 1e-8)
        input_tensor = torch.from_numpy(input_tensor)[None, None].to(
            self.device
        )  # (1, 1, D, H, W)

        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        flip_sets = self._get_flip_sets()
        prob_sum = torch.zeros(input_tensor.shape[2:], dtype=torch.float32, device=self.device)

        with (
            torch.inference_mode(),
            torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=use_bf16),
        ):
            for dims in flip_sets:
                flipped_tensor = torch.flip(input_tensor, dims) if dims else input_tensor
                # use sliding window inference for whole image prediction (batch size = 1, so no need to split into smaller batches)
                logits = sliding_window_inference(
                    inputs=flipped_tensor,
                    roi_size=self.patch_size,  # e.g. (192, 192, 192)
                    sw_batch_size=self.sw_batch_size,
                    predictor=self.model,  # eval mode -> returns one full-res tensor
                    overlap=self.sw_overlap,  # MONAI default is 0.25; 0.5 is the nnU-Net choice
                    mode="gaussian",  # default is "constant" (plain average)
                    sigma_scale=0.125,  # 1/8 of the patch size, as nnU-Net
                    padding_mode="constant",
                    cval=0.0,  # pad value; 0 = mean after your z-score normalisation
                ).float()

                if dims:
                    # undo the flip
                    logits = torch.flip(logits, dims)                  
                prob_sum += torch.sigmoid(logits[0, 0])

        return (prob_sum / len(flip_sets)).cpu().numpy()  # float32 (D, H, W), values 0..1


if __name__ == "__main__":
    model_checkpoint_path = (
        Path(__file__).resolve().parents[1]
        / "training/checkpoints/best-20261213-1409-epoch016-val_loss1.0777.ckpt"
    )
    predictor = VesuviusPredictor(model_checkpoint_path)

    # Dummy input volume (D, H, W), uint8 like the raw CT scans.
    rng = np.random.default_rng(0)
    dummy_volume = rng.integers(0, 256, size=(320, 320, 320), dtype=np.uint8)

    # Perform inference
    prediction = predictor(dummy_volume)
    print("Prediction shape:", tuple(prediction.shape))  # (320, 320, 320)
    print("Values:", np.unique(prediction).tolist())
    print(f"Surface fraction: {prediction.mean():.2%}")
