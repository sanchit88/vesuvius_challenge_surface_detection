import numpy as np
from scipy import ndimage as ndi
from skimage.filters import apply_hysteresis_threshold

CONN26 = np.ones((3, 3, 3), dtype=bool)  # 26-connectivity, as the VOI metric uses


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Remove 26-connected pieces smaller than `min_size` voxels."""
    if min_size <= 1 or not mask.any():
        return mask
    labels, _ = ndi.label(mask, structure=CONN26)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False  # background
    return keep[labels]


def postprocess(
    probs: np.ndarray,
    t_low: float = 0.3,
    t_high: float = 0.8,
    close_radius_zyx: tuple[int, int, int] = (2, 1, 1),
    min_size: int = 1000,
    fill_cavities: bool = False,
) -> np.ndarray:
    """
    Args:
        probs: surface probabilities in [0, 1], shape (D, H, W).
        t_low: voxels above this are kept if they connect to a voxel above `t_high`.
        t_high: confident seed threshold.
        close_radius_zyx: closing radius per axis (z, y, x); 0 disables an axis, all 0 disables closing.
        min_size: pieces smaller than this (voxels) are removed.
        fill_cavities: fill fully enclosed empty pockets (risky with touching sheets).
    """
    # Hysteresis: keep voxels above `t_low` if they connect to a voxel above `t_high`.
    # For sure discard voxels below `t_low`, and for sure keep voxels above `t_high`.
    mask = apply_hysteresis_threshold(probs, t_low, t_high)

    # Morphological (anisotropic) closing: dilate then erode with a box larger along z.
    # Close gaps within a sheet but can also merge nearby sheets if the radius is too large.
    if any(close_radius_zyx):
        rz, ry, rx = close_radius_zyx
        structure_element = np.ones((2 * rz + 1, 2 * ry + 1, 2 * rx + 1), dtype=bool)
        # pad so closing doesn't erode away structures touching the volume edge
        pad = max(close_radius_zyx)
        mask = ndi.binary_closing(np.pad(mask, pad), structure=structure_element)[
            pad:-pad, pad:-pad, pad:-pad
        ]

    # Removal small fragments below the threshold
    mask = remove_small_components(mask, min_size)

    # Lastly and optionally fill fully enclosed cavities
    if fill_cavities:
        mask = ndi.binary_fill_holes(mask)

    return mask.astype(np.uint8)  # uint8 for consistency with the rest of the repo
