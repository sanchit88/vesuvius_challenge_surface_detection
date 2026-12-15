# testing for some validation samples and visualize the results
"""
Run the trained model on one validation volume and save the outputs.

For the chosen volume (by name, or random) this script:
  1. predicts the surface mask with VesuviusPredictor (inference/predict.py)
  2. scores it against the ground truth on labeled voxels only (ignore label 2 is skipped):
     Dice, IoU, precision and recall
  3. saves to <out_dir>/<volume name>/:
       pred.tif       predicted mask (D, H, W), uint8 0 / 1, same layout as the input TIFF
       metrics.json   the scores, timings and settings
       compare.png    axial / coronal / sagittal slices: image | ground truth | prediction | errors

Usage:
  python inference/test.py --name <file_stem>
  python inference/test.py --checkpoint path/to/best.ckpt --val_dir path/to/val --seed 3
"""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # repo root, for `vesuvius` (as in predict.py)

import numpy as np
from metrics import combined_score
from postprocessing import postprocess
from predict import VesuviusPredictor  # inference/predict.py (same folder as this file)

from vesuvius.utils import load_volume

# ---- defaults (edit these for VS Code runs) --------------------------------------------
DEFAULT_CHECKPOINT = (
    REPO_ROOT / "training/checkpoints/best-20261214-0521-epoch053-val_dice0.3272.ckpt"
)
DEFAULT_VAL_DIR = Path(
    "/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection/"
    "model_training_data/val_for_submission"
)
out_dirname = f"{DEFAULT_CHECKPOINT.stem}-outputs"
DEFAULT_OUT_DIR = (
    Path(
        "/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection"
    )
    / out_dirname
)
# -----------------------------------------------------------------------------------------

SURFACE, IGNORE = 1, 2


def main():
    parser = argparse.ArgumentParser(
        description="Predict and evaluate one validation volume."
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument(
        "--val_dir",
        type=Path,
        default=DEFAULT_VAL_DIR,
        help="Folder with images/ and masks/.",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed for the random pick."
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    image_dir, mask_dir = args.val_dir / "images", args.val_dir / "masks"
    names = sorted(
        p.stem for p in image_dir.glob("*.tif") if (mask_dir / p.name).exists()
    )
    if not names:
        raise RuntimeError(
            f"No image/mask TIFF pairs found in {image_dir} and {mask_dir}"
        )
    print(f"Found {len(names)} volumes in {image_dir} and {mask_dir}.")

    results = {"without_post": [], "with_post": []}
    for name in names:
        print(f"Iterating over volume: {name} ...")
        image = load_volume(image_dir / f"{name}.tif")
        mask = load_volume(mask_dir / f"{name}.tif")
        if image.shape != mask.shape:
            raise ValueError(
                f"Shape mismatch: image {image.shape} vs mask {mask.shape}"
            )

        # Perform inference
        predictor = VesuviusPredictor(args.checkpoint, threshold=args.threshold)
        probs = predictor.predict_proba(image)

        # Check the results with and without postprocessing
        preds = {
            "without_post": (probs > args.threshold).astype(np.uint8),
            "with_post": postprocess(probs),
        }

        for kind, pred in preds.items():
            metrics_result = combined_score(pred, mask)
            results[kind].append(metrics_result)
            print(
                f"  {kind:4s} | Dice {metrics_result['dice']:.4f} | Combined {metrics_result['combined']:.4f} | "
                f"Topo {metrics_result['topo_score_proxy']:.4f} | SurfaceDice {metrics_result['surface_dice']:.4f} | "
                f"VOI {metrics_result['voi_score']:.4f}"
            )

    print("Overall mean results:")
    for kind, ms in results.items():
        print(
            f"{kind:4s} mean: Dice {np.mean([m['dice'] for m in ms]):.4f} | "
            f"Combined {np.mean([m['combined'] for m in ms]):.4f}"
        )


if __name__ == "__main__":
    main()
