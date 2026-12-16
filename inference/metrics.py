import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number
from skimage.metrics import variation_of_information

CONN26 = np.ones((3, 3, 3), dtype=bool)  # foreground: 26-connectivity
CONN6 = ndi.generate_binary_structure(3, 1)  # background: 6-connectivity

SURFACE, IGNORE = 1, 2


def compute_dice(pred: np.ndarray, mask: np.ndarray) -> dict:
    """Dice, IoU, precision, recall of the surface class on labeled voxels (mask != 2)."""
    valid = mask != IGNORE
    p = (pred == 1) & valid
    t = (mask == SURFACE) & valid
    tp = int((p & t).sum())
    fp = int((p & ~t).sum())
    fn = int((~p & t).sum())
    return {
        "dice": 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0,
        "pred_surface_fraction": float(p.sum() / max(valid.sum(), 1)),
        "true_surface_fraction": float(t.sum() / max(valid.sum(), 1)),
        "ignore_fraction": float(1 - valid.mean()),
    }


def surface_dice(pred, gt, tol=2.0):
    """Share of boundary voxels (of both masks) lying within `tol` voxels of the other mask's boundary."""
    if not pred.any() and not gt.any():
        return 1.0
    if not pred.any() or not gt.any():
        return 0.0
    surf_p = pred & ~ndi.binary_erosion(pred, CONN6)
    surf_g = gt & ~ndi.binary_erosion(gt, CONN6)
    dist_to_g = ndi.distance_transform_edt(
        ~surf_g
    )  # distance of every voxel to gt's boundary
    dist_to_p = ndi.distance_transform_edt(~surf_p)
    hits = (dist_to_g[surf_p] <= tol).sum() + (dist_to_p[surf_g] <= tol).sum()
    return float(hits / (surf_p.sum() + surf_g.sum()))


def voi_score(pred, gt):
    """1 / (1 + 0.3 * VOI) over 26-connected components (1 = pieces match one to one)."""
    lab_p, _ = ndi.label(pred, CONN26)
    lab_g, _ = ndi.label(gt, CONN26)
    h_split, h_merge = variation_of_information(
        lab_g, lab_p
    )  # split: gt cut into pieces; merge: pieces joined
    return float(1.0 / (1.0 + 0.3 * (h_split + h_merge)))


def betti_numbers(mask):
    """(b0, b1, b2) = (pieces, tunnels/holes, enclosed cavities) of a 3D binary mask."""
    if not mask.any():
        return 0, 0, 0
    _, b0 = ndi.label(mask, CONN26)
    bg, n_bg = ndi.label(~mask, CONN6)
    faces = np.concatenate(
        [
            bg[0].ravel(),
            bg[-1].ravel(),
            bg[:, 0].ravel(),
            bg[:, -1].ravel(),
            bg[:, :, 0].ravel(),
            bg[:, :, -1].ravel(),
        ]
    )
    b2 = n_bg - len(
        np.setdiff1d(np.unique(faces), [0])
    )  # background pockets not touching the border
    chi = euler_number(mask, connectivity=3)  # Euler characteristic = b0 - b1 + b2
    b1 = b0 + b2 - chi
    return int(b0), int(b1), int(b2)


def topo_score_proxy(pred, gt, weights=(0.34, 0.33, 0.33)):
    """Per dimension 2*min/(p+g) of the Betti numbers (1 = same counts), weighted average."""
    bp, bg = betti_numbers(pred), betti_numbers(gt)
    per_dim = [1.0 if p == g == 0 else 2 * min(p, g) / (p + g) for p, g in zip(bp, bg)]
    return float(np.dot(weights, per_dim)), bp, bg


def combined_score(pred, label, tol=2.0):
    """pred: 0/1, label: 0/1/2. Label 2 counts as background in the ground truth; predictions
    there are NOT removed (as in the official metric), so surface predicted inside ignore
    regions can cost points."""
    pred = pred.astype(bool)
    gt = label == 1
    topo, b_pred, b_gt = topo_score_proxy(pred, gt)
    sdice = surface_dice(pred, gt, tol)
    voi = voi_score(pred, gt)
    dice_score = compute_dice(pred, label)["dice"]
    return {
        "combined": 0.30 * topo + 0.35 * sdice + 0.35 * voi,
        "topo_score_proxy": topo,
        "surface_dice": sdice,
        "voi_score": voi,
        "dice": dice_score,
    }
