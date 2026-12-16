"""
Mean and std of every volume in train_images, coloured by scroll.

Run:
    python explorations/volume_mean_std.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import tifffile

DATA_DIR = Path(
    "/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection"
)
EXCLUDE_ZEROS = False  # True: compute stats on non-zero voxels only


def main():
    image_dir = DATA_DIR / "train_images"
    df = pd.read_csv(DATA_DIR / "train.csv", dtype={"id": str, "scroll_id": str})

    data_metrics = []
    for k, (vid, scroll_id) in enumerate(zip(df["id"], df["scroll_id"]), 1):
        path = image_dir / f"{vid}.tif"
        if not path.exists():  # some ids in train.csv have no file
            continue
        vol = tifffile.imread(path)
        if EXCLUDE_ZEROS:
            vol = vol[vol > 0]
        data_metrics.append({"id": vid, "scroll_id": scroll_id, "mean": vol.mean(), "std": vol.std()})
        if k % 50 == 0:
            print(f"{k}/{len(df)}")

    stats = pd.DataFrame(data_metrics)
    stats.to_csv(Path(__file__).resolve().parent / "volume_mean_std.csv", index=False)
    print(f"{len(stats)} volumes")
    print(stats.groupby("scroll_id")[["mean", "std"]].agg(["mean", "min", "max"]).round(1))

    fig, ax = plt.subplots(figsize=(10, 7))
    for scroll_id, d in stats.groupby("scroll_id"):
        ax.scatter(d["mean"], d["std"], s=16, alpha=0.7, label=f"{scroll_id} (n={len(d)})")

    ax.set_xlabel("volume mean intensity")
    ax.set_ylabel("volume std")
    title = "Mean and std of every training volume"
    if EXCLUDE_ZEROS:
        title += " (non-zero voxels only)"
    ax.set_title(title)
    ax.legend(title="scroll")
    ax.grid(alpha=0.3)
    fig.tight_layout()

    out_png = Path(__file__).resolve().parent / "volume_mean_std.png"
    fig.savefig(out_png, dpi=150)
    print(f"saved {out_png}")
    plt.show()


if __name__ == "__main__":
    main()