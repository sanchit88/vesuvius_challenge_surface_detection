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
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # repo root, for `vesuvius` (as in predict.py)

import matplotlib
import numpy as np
import tifffile
from predict import VesuviusPredictor  # inference/predict.py (same folder as this file)

from vesuvius.utils import load_volume

# ---- defaults (edit these for VS Code runs) --------------------------------------------
DEFAULT_CHECKPOINT = (
    REPO_ROOT / "training/checkpoints/best-20261213-1409-epoch016-val_loss1.0777.ckpt"
)
DEFAULT_VAL_DIR = Path(
    "/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection/"
    "model_training_data/val"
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


def compute_metrics(pred: np.ndarray, mask: np.ndarray) -> dict:
    """Dice, IoU, precision, recall of the surface class on labeled voxels (mask != 2)."""
    valid = mask != IGNORE
    p = (pred == 1) & valid
    t = (mask == SURFACE) & valid
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0,
        "iou": tp / (tp + fp + fn) if (tp + fp + fn) else 1.0,
        "precision": tp / (tp + fp) if (tp + fp) else 1.0,
        "recall": tp / (tp + fn) if (tp + fn) else 1.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "pred_surface_fraction": float(p.sum() / max(valid.sum(), 1)),
        "true_surface_fraction": float(t.sum() / max(valid.sum(), 1)),
        "ignore_fraction": float(1 - valid.mean()),
    }


def pick_slices(mask: np.ndarray) -> tuple[int, int, int]:
    """Per axis, the slice with the most ground-truth surface (centre if there is none)."""
    surface = mask == SURFACE
    if not surface.any():
        return tuple(s // 2 for s in mask.shape)
    return (
        int(surface.sum(axis=(1, 2)).argmax()),
        int(surface.sum(axis=(0, 2)).argmax()),
        int(surface.sum(axis=(0, 1)).argmax()),
    )


def error_rgb(img2d, mask2d, pred2d, vmin, vmax):
    """Greyscale image with TP green, FP red, FN blue and ignore regions darkened."""
    grey = np.clip((img2d.astype(np.float32) - vmin) / (vmax - vmin + 1e-8), 0, 1)
    rgb = np.stack([grey] * 3, axis=-1)
    valid = mask2d != IGNORE
    gt = (mask2d == SURFACE) & valid
    pr = (pred2d == 1) & valid
    rgb[~valid] *= 0.35  # ignore: darker
    for sel, colour in (
        (gt & pr, (0.1, 0.9, 0.1)),  # true positive: green
        (~gt & pr, (0.95, 0.1, 0.1)),  # false positive: red
        (gt & ~pr, (0.2, 0.4, 1.0)),  # false negative: blue
    ):
        rgb[sel] = 0.35 * rgb[sel] + 0.65 * np.array(colour)
    return rgb


def save_figure(image, mask, pred, name, metrics, out_path, show):
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch

    label_cmap = ListedColormap(["black", "gold", "#2f4b7c"])
    label_norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], label_cmap.N)
    vmin, vmax = np.percentile(image, [1, 99])
    z, y, x = pick_slices(mask)

    fig, axes = plt.subplots(3, 4, figsize=(17, 13))
    for row, (view, axis, idx) in enumerate(
        [("axial", 0, z), ("coronal", 1, y), ("sagittal", 2, x)]
    ):
        img2d, msk2d, prd2d = (np.take(v, idx, axis=axis) for v in (image, mask, pred))
        axes[row, 0].imshow(img2d, cmap="gray", vmin=vmin, vmax=vmax)
        axes[row, 0].set_title(f"{view} image ({'zyx'[axis]}={idx})")
        axes[row, 1].imshow(
            msk2d, cmap=label_cmap, norm=label_norm, interpolation="nearest"
        )
        axes[row, 1].set_title("ground truth")
        axes[row, 2].imshow(
            prd2d, cmap=label_cmap, norm=label_norm, interpolation="nearest"
        )
        axes[row, 2].set_title("prediction")
        axes[row, 3].imshow(
            error_rgb(img2d, msk2d, prd2d, vmin, vmax), interpolation="nearest"
        )
        axes[row, 3].set_title("errors")
        for ax in axes[row]:
            ax.axis("off")

    fig.legend(
        handles=[
            Patch(color="gold", label="surface (1)"),
            Patch(color="#2f4b7c", label="ignore (2)"),
            Patch(color=(0.1, 0.9, 0.1), label="correct surface (TP)"),
            Patch(color=(0.95, 0.1, 0.1), label="false surface (FP)"),
            Patch(color=(0.2, 0.4, 1.0), label="missed surface (FN)"),
        ],
        loc="lower center",
        ncol=5,
    )
    fig.suptitle(
        f"{name}   shape={image.shape}\n"
        f"Dice {metrics['dice']:.3f} | IoU {metrics['iou']:.3f} | "
        f"precision {metrics['precision']:.3f} | recall {metrics['recall']:.3f}"
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(out_path, dpi=110)
    if show:
        plt.show()
    plt.close(fig)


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
        "--name", default=None, help="Volume file stem; random if omitted."
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed for the random pick."
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--out_dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--show", action="store_true", help="Also open the figure in a window."
    )
    args = parser.parse_args()

    image_dir, mask_dir = args.val_dir / "images", args.val_dir / "masks"
    if args.name is None:
        names = sorted(
            p.stem for p in image_dir.glob("*.tif") if (mask_dir / p.name).exists()
        )
        if not names:
            raise RuntimeError(
                f"No image/mask TIFF pairs found in {image_dir} and {mask_dir}"
            )
        name = random.Random(args.seed).choice(names)
    else:
        name = args.name

    print(f"volume: {name}")
    image = load_volume(image_dir / f"{name}.tif")
    mask = load_volume(mask_dir / f"{name}.tif")
    if image.shape != mask.shape:
        raise ValueError(f"Shape mismatch: image {image.shape} vs mask {mask.shape}")
    print(f"shape: {image.shape}, dtype: {image.dtype}")

    # Perform inference
    predictor = VesuviusPredictor(args.checkpoint, threshold=args.threshold)
    pred = predictor(image)

    metrics = compute_metrics(pred, mask)
    print(
        f"Dice {metrics['dice']:.4f} | IoU {metrics['iou']:.4f} | "
        f"precision {metrics['precision']:.4f} | recall {metrics['recall']:.4f}"
    )

    out_dir = args.out_dir / name
    out_dir.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(out_dir / "pred.tif", pred)

    # Save the results
    save_figure(image, mask, pred, name, metrics, out_dir / "compare.png", args.show)


if __name__ == "__main__":
    main()
