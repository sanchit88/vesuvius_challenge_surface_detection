from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageSequence

DATA_DIR = Path(
    "/Users/sanchit/Documents/Projects/datasets/vesuvius-challenge-surface-detection"
)


def check_directory(path: Path):
    """
    Check if a directory exists.

    Args:
        path (Path): Path to the directory.
    """
    if not path.exists():
        raise FileNotFoundError(f"Directory {path} does not exist.")
    if not path.is_dir():
        raise NotADirectoryError(f"{path} is not a directory.")


def check_file(path: Path):
    """
    Check if a file exists.

    Args:
        path (Path): Path to the file.
    """
    if not path.exists():
        raise FileNotFoundError(f"File {path} does not exist.")
    if not path.is_file():
        raise FileNotFoundError(f"{path} is not a file.")


def load_volume(path) -> np.ndarray:
    """
    Load a volume from a file.

    Args:
        path (str): Path to the file.
    """

    with Image.open(path) as img:
        volume = np.stack(
            [np.asarray(page) for page in ImageSequence.Iterator(img)], axis=0
        )
    return volume


def main():
    """
    Main function to load and process the training images and labels.
    """

    # 1. First check if the directories and files exist
    train_images_dir = DATA_DIR / "train_images"
    train_labels_dir = DATA_DIR / "train_labels"
    train_csv = DATA_DIR / "train.csv"
    check_directory(train_images_dir)
    check_directory(train_labels_dir)
    check_file(train_csv)

    # 2. Load the training images and labels and csv file
    # Load training images
    train_images = []
    for image_file in train_images_dir.glob("*.tif"):
        volume = load_volume(image_file)
        train_images.append(volume)
        # print(f"Loaded image: {image_file.name}, shape: {volume.shape}")

    # Load training labels
    train_labels = []
    for label_file in train_labels_dir.glob("*.tif"):
        volume = load_volume(label_file)
        train_labels.append(volume)
        # print(f"Loaded label: {label_file.name}, shape: {volume.shape}")

    df_train = pd.read_csv(train_csv)
    print(f"Total training images loaded: {len(train_images)}")  # 786
    print(f"Total training labels loaded: {len(train_labels)}")  # 786
    # There are more entries in the CSV than the number of images and labels, as some images may not have corresponding labels.
    print(f"Training CSV loaded with {len(df_train)} entries.")  # 806

    # 3. Check if the shapes of the images and labels match and what are the unique shapes of the images and labels
    for train_image, train_label in zip(train_images, train_labels):
        if train_image.shape != train_label.shape:
            raise ValueError(
                f"Image shape {train_image.shape} does not match label shape {train_label.shape}."
            )  # this did not happen!
    train_image_shapes = {img.shape for img in train_images}
    train_label_shapes = {label.shape for label in train_labels}
    print(f"Unique image shapes: {train_image_shapes}")
    print(f"Unique label shapes: {train_label_shapes}")
    # Bad - no single shape for all the training data but at least pairs are matching.
    # {(384, 384, 384), (320, 320, 320), (256, 256, 256)}

    # 4. Investigate mis-matches between the CSV and the images/labels and keep a filtered copy of CSV file
    image_ids = {img_file.stem for img_file in train_images_dir.glob("*.tif")}
    label_ids = {label_file.stem for label_file in train_labels_dir.glob("*.tif")}
    csv_ids = set(df_train["id"].astype(str))
    missing_ids = csv_ids - image_ids
    print(
        f"IDs in CSV but not in images & labels training data: {missing_ids}"
    )  # we should ignore them!
    # keep only volumes that exist on disk
    # ids in the csv are ints, file names are strings: make them the same type
    df_train["id"] = df_train["id"].astype(str)
    filt_df_train = df_train[df_train["id"].isin(image_ids & label_ids)].reset_index(
        drop=True
    )
    print("usable volumes:", len(filt_df_train))  # should be 786
    print(filt_df_train["scroll_id"].value_counts())  # check text file.
    # Since to avoid data leakage, I will use following validation strategy:
    # use scroll_id 34117, 35360, 26010 (675 volumes) for training and 26002, 44430, 53997 (111 volumes) for validation.
    # 85.87 % of the data will be used for training and 14.12 % for validation.


if __name__ == "__main__":
    main()
