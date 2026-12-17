"""
Mean and std of every volume in train_images, coloured by scroll.

Run:
    python explorations/volume_mean_std.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

DATA_DIR = Path(
    "/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection"
)
EXCLUDE_ZEROS = False  # True: compute stats on non-zero voxels only
LABEL_NAMES = {0: "0 · background", 1: "1 · surface", 2: "2 · ignore"}


def plot_intensity_distribution():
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
        data_metrics.append(
            {"id": vid, "scroll_id": scroll_id, "mean": vol.mean(), "std": vol.std()}
        )
        if k % 50 == 0:
            print(f"{k}/{len(df)}")

    stats = pd.DataFrame(data_metrics)
    stats.to_csv(Path(__file__).resolve().parent / "volume_mean_std.csv", index=False)
    print(f"{len(stats)} volumes")
    print(
        stats.groupby("scroll_id")[["mean", "std"]].agg(["mean", "min", "max"]).round(1)
    )

    fig, ax = plt.subplots(figsize=(10, 7))
    for scroll_id, d in stats.groupby("scroll_id"):
        ax.scatter(
            d["mean"], d["std"], s=16, alpha=0.7, label=f"{scroll_id} (n={len(d)})"
        )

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


def plot_labels_distribution():
    label_dir = DATA_DIR / "train_labels"
    df = pd.read_csv(DATA_DIR / "train.csv", dtype={"id": str, "scroll_id": str})

    rows = []
    for k, (vid, scroll_id) in enumerate(zip(df["id"], df["scroll_id"]), 1):
        path = label_dir / f"{vid}.tif"
        if not path.exists():  # some ids in train.csv have no file
            continue
        mask = tifffile.imread(path)
        counts = np.bincount(mask.ravel(), minlength=3)
        if len(counts) > 3:
            print(
                f"warning: {vid} has unexpected label values {np.nonzero(counts[3:])[0] + 3}"
            )
        rows.append(
            {
                "id": vid,
                "scroll_id": scroll_id,
                "n0": counts[0],
                "n1": counts[1],
                "n2": counts[2],
            }
        )
        if k % 50 == 0:
            print(f"{k}/{len(df)}")

    stats = pd.DataFrame(rows)
    totals = stats[["n0", "n1", "n2"]].sum().to_numpy()
    share = totals / totals.sum()

    print(f"{len(stats)} masks")
    for label, n, s in zip(LABEL_NAMES.values(), totals, share):
        print(f"  {label:<16} {n:>15,d} voxels  {s:6.1%}")

    # share of each label per scroll, as a quick extra check
    per_scroll = stats.groupby("scroll_id")[["n0", "n1", "n2"]].sum()
    print(
        (per_scroll.div(per_scroll.sum(axis=1), axis=0) * 100)
        .round(1)
        .rename(columns={"n0": "% bg", "n1": "% surface", "n2": "% ignore"})
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(
        list(LABEL_NAMES.values()),
        totals,
        color=["#9AA5B1", "#E07B24", "#C9CED6"],
        edgecolor="#333",
    )
    for bar, n, s in zip(bars, totals, share):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{s:.1%}\n({n / 1e9:.2f} B voxels)",
            ha="center",
            va="bottom",
            fontsize=11,
        )

    ax.set_ylabel("number of voxels")
    ax.set_title(f"Label frequencies over {len(stats)} training masks")
    ax.set_ylim(0, totals.max() * 1.18)  # room for the labels above the bars
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out_png = Path(__file__).resolve().parent / "label_frequencies.png"
    fig.savefig(out_png, dpi=150)
    print(f"saved {out_png}")
    plt.show()


if __name__ == "__main__":
    # plot_intensity_distribution()

    plot_labels_distribution()
