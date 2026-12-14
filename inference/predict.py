import os

# On Apple Silicon, run any op that MPS doesn't support yet on the CPU instead of crashing.
# This must be set before torch is imported, so import model.py before torch in your scripts
# (or export PYTORCH_ENABLE_MPS_FALLBACK=1 in your shell).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from monai.inferers import sliding_window_inference

from vesuvius.model import UNet3D


class VesuviusPredictor:
    def __init__(self, model_checkpoint_path: str):
        """
        Initialize the VesuviusPredictor with a trained UNet3D model.

        Args:
            model_checkpoint_path (str): Path to the PyTorch Lightning checkpoint file.
        """
        self.model = self._load_model_from_checkpoint(model_checkpoint_path)
        self.model.eval()  # Set the model to evaluation mode

    def _load_model_from_checkpoint(self, model_checkpoint_path: str) -> UNet3D:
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

    def __call__(self, input_tensor: torch.Tensor) -> torch.Tensor:
        """
        Perform inference using the trained model on the input tensor.

        Args:
            input_tensor (torch.Tensor): Input tensor of shape (1, 1, D, H, W).

        Returns:
            torch.Tensor: The predicted output tensor.
        """
        with torch.no_grad():
            # use sliding window inference for whole image prediction (batch size = 1, so no need to split into smaller batches)
            logits = sliding_window_inference(
                inputs=input_tensor,
                roi_size=self.patch_size,  # e.g. (192, 192, 192)
                sw_batch_size=self.sw_batch_size,
                predictor=self.model,  # eval mode -> returns one full-res tensor
                overlap=self.sw_overlap,  # MONAI default is 0.25; 0.5 is the nnU-Net choice
                mode="gaussian",  # default is "constant" (plain average)
                sigma_scale=0.125,  # 1/8 of the patch size, as nnU-Net
                padding_mode="constant",
                cval=0.0,  # pad value; 0 = mean after your z-score normalisation
            ).float()
            output = torch.argmax(logits, dim=1)  # Get the predicted class labels

        return output


if __name__ == "__main__":
    # Example usage
    model_checkpoint_path = "../training/checkpoints/best-20261213-1409-epoch016-val_loss1.0777.ckpt"  # Update this path to your checkpoint file
    predictor = VesuviusPredictor(model_checkpoint_path)

    # Create a dummy input tensor (1, 1, D, H, W)
    dummy_input = torch.randn(1, 1, 320, 320, 320)  # Adjust dimensions as needed

    # Perform inference
    prediction = predictor(dummy_input)
    print("Prediction shape:", prediction.shape)
