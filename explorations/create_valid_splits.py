import shutil
from pathlib import Path

import pandas as pd
from PIL import Image

DATA_DIR = Path(
    "/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection"
)
OUT_DATA_DIR = Path(
    "/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection/model_training_data"
)
TRAIN_SCROLLS = ["34117", "35360", "26010"]
VAL_SCROLLS = ["26002", "44430", "53997"]
EXPECTED = {"train": 675, "val": 111}


def get_shape(path):
    """Shape (Z, Y, X) from the TIFF header, without loading the pixels."""
    with Image.open(path) as img:
        return (img.n_frames, img.height, img.width)


def main():

    images_dir = DATA_DIR / "train_images"
    labels_dir = DATA_DIR / "train_labels"

    # Read the csv with ids as strings (file names are strings)
    df = pd.read_csv(DATA_DIR / "train.csv", dtype={"id": str, "scroll_id": str})

    # Keep only ids that have both an image and a mask on disk (drops the 20 without files)
    image_ids = {p.stem for p in images_dir.glob("*.tif")}
    label_ids = {p.stem for p in labels_dir.glob("*.tif")}
    df = df[df["id"].isin(image_ids & label_ids)].reset_index(drop=True)
    print(f"volumes with image and mask: {len(df)}")
    assert len(df) > 0, "no ids matched the files; check --data-dir"

    # Filter the dataframe to only include the train and val scrolls
    train_ids = df.loc[df["scroll_id"].isin(TRAIN_SCROLLS), "id"].tolist()
    val_ids = df.loc[df["scroll_id"].isin(VAL_SCROLLS), "id"].tolist()
    print(f"train: {len(train_ids)}, val: {len(val_ids)}")  # expect 675 and 111

    # Create the output split based folders
    for split in ["train", "val"]:
        (OUT_DATA_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (OUT_DATA_DIR / split / "masks").mkdir(parents=True, exist_ok=True)

    # Go over the ids and copy image + mask into the new structure
    for split, ids in [("train", train_ids), ("val", val_ids)]:
        for id in ids:
            shutil.copy2(
                images_dir / f"{id}.tif", OUT_DATA_DIR / split / "images" / f"{id}.tif"
            )
            shutil.copy2(
                labels_dir / f"{id}.tif", OUT_DATA_DIR / split / "masks" / f"{id}.tif"
            )
        print(f"{split}: done, {len(ids)} volumes")

    # Verify: every folder has the expected files, and images and masks pair up
    for split, ids in [("train", train_ids), ("val", val_ids)]:
        imgs = {p.stem for p in (OUT_DATA_DIR / split / "images").glob("*.tif")}
        msks = {p.stem for p in (OUT_DATA_DIR / split / "masks").glob("*.tif")}
        expected = set(ids)
        ok = imgs == msks == expected
        print(f"{split}: {len(imgs)} images, {len(msks)} masks, pairs match: {ok}")
        assert ok, f"{split}: files on disk do not match the split"

    assert not set(train_ids) & set(val_ids), "an id is in both train and val!"


def verify_split():
    images_dir = DATA_DIR / "train_images"
    labels_dir = DATA_DIR / "train_labels"

    # Read the csv with ids as strings (file names are strings)
    df = pd.read_csv(DATA_DIR / "train.csv", dtype={"id": str, "scroll_id": str})

    # Keep only ids that have both an image and a mask on disk (drops the 20 without files)
    image_ids = {p.stem for p in images_dir.glob("*.tif")}
    label_ids = {p.stem for p in labels_dir.glob("*.tif")}
    df = df[df["id"].isin(image_ids & label_ids)].reset_index(drop=True)
    print(f"volumes with image and mask: {len(df)}")
    assert len(df) > 0, "no ids matched the files; check --data-dir"

    # Filter the dataframe to only include the train and val scrolls
    train_ids = df.loc[df["scroll_id"].isin(TRAIN_SCROLLS), "id"].tolist()
    val_ids = df.loc[df["scroll_id"].isin(VAL_SCROLLS), "id"].tolist()
    for split, ids in [("train", train_ids), ("val", val_ids)]:
        img_dir = OUT_DATA_DIR / split / "images"
        msk_dir = OUT_DATA_DIR / split / "masks"

        # 1. one-to-one: same ids in images/, masks/ and the id list
        img_ids = {p.stem for p in img_dir.glob("*.tif")}
        msk_ids = {p.stem for p in msk_dir.glob("*.tif")}
        print(
            f"\n{split}: {len(img_ids)} images, {len(msk_ids)} masks, {len(ids)} expected"
        )
        print("  images without mask:", sorted(img_ids - msk_ids))
        print("  masks without image:", sorted(msk_ids - img_ids))
        print("  expected but missing:", sorted(set(ids) - img_ids))

    shape_mismatch = []
    for vid in ids:
        img_path = img_dir / f"{vid}.tif"
        msk_path = msk_dir / f"{vid}.tif"

        # Image and mask have the same shape
        img_shape, msk_shape = get_shape(img_path), get_shape(msk_path)
        if img_shape != msk_shape:
            shape_mismatch.append((vid, img_shape, msk_shape))


if __name__ == "__main__":
    # main()

    verify_split()
