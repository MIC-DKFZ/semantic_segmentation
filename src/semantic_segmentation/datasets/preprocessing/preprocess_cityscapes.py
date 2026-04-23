import argparse
import shutil
from pathlib import Path

import numpy as np
from vidata.io import load_image, save_image
from vidata.utils.multiprocess import multiprocess_iter

from semantic_segmentation.datasets.preprocessing.utils import get_file_names

ignore_label = 255
label_mapping = {
    -1: ignore_label,
    0: ignore_label,
    1: ignore_label,
    2: ignore_label,
    3: ignore_label,
    4: ignore_label,
    5: ignore_label,
    6: ignore_label,
    7: 0,
    8: 1,
    9: ignore_label,
    10: ignore_label,
    11: 2,
    12: 3,
    13: 4,
    14: ignore_label,
    15: ignore_label,
    16: ignore_label,
    17: 5,
    18: ignore_label,
    19: 6,
    20: 7,
    21: 8,
    22: 9,
    23: 10,
    24: 11,
    25: 12,
    26: 13,
    27: 14,
    28: 15,
    29: ignore_label,
    30: ignore_label,
    31: 16,
    32: 17,
    33: 18,
}

# fmt: off
CLASSES = ['road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign',
           'vegetation', 'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train',
           'motorcycle', 'bicycle']
# fmt: on


def process_label(file_in: str, file_out: str) -> None:
    """Process a single file."""
    mask_34, _ = load_image(file_in)
    mask_19 = np.zeros_like(mask_34)
    for k, v in label_mapping.items():
        mask_19[mask_34 == k] = v
    save_image(mask_19, file_out)


def preprocess_cityscapes(input_dir, output_dir, num_processes):
    """Preprocess the cityscapes dataset by remapping the class ids into the 19 class format."""
    ds_name = "Cityscapes"
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) / ds_name
    output_dir.mkdir(parents=True, exist_ok=True)

    len_train = 2975
    len_val = 500

    with open(output_dir / "labels.txt", "w") as f:
        for idx, name in enumerate(CLASSES):
            f.write(f"{idx}: {name}\n")

    # --- 1. Process Images --- #
    path_train = input_dir / "leftImg8bit_trainvaltest" / "leftImg8bit" / "train"
    path_val = input_dir / "leftImg8bit_trainvaltest" / "leftImg8bit" / "val"
    pattern_train = "*/*"
    pattern_val = "*/*"
    ftype = ".png"
    print(f"Preprocessed {ds_name} images will be stored in: {output_dir / 'images'}")

    train_img_in, train_img_out = get_file_names(
        path_train, ftype, pattern_train, output_dir / "images" / "train", len_train
    )
    val_img_in, val_img_out = get_file_names(
        path_val, ftype, pattern_val, output_dir / "images" / "val", len_val
    )
    files_in = train_img_in + val_img_in
    files_out = train_img_out + val_img_out

    multiprocess_iter(
        shutil.copy,
        iterables={"src": files_in, "dst": files_out},
        p=num_processes,
        desc=f"Processing {ds_name} Images",
    )

    # --- 2. Process Labels --- #
    path_train = input_dir / "gtFine_trainvaltest" / "gtFine" / "train"
    path_val = input_dir / "gtFine_trainvaltest" / "gtFine" / "val"
    pattern_train = "*/*gtFine_labelIds"
    pattern_val = "*/*gtFine_labelIds"
    ftype = ".png"
    print(f"Preprocessed {ds_name} labels will be stored in: {output_dir / 'labels'}")

    train_lbl_in, train_lbl_out = get_file_names(
        path_train, ftype, pattern_train, output_dir / "labels" / "train", len_train
    )
    val_lbl_in, val_lbl_out = get_file_names(
        path_val, ftype, pattern_val, output_dir / "labels" / "val", len_val
    )
    files_in = train_lbl_in + val_lbl_in
    files_out = train_lbl_out + val_lbl_out

    multiprocess_iter(
        process_label,
        iterables={"file_in": files_in, "file_out": files_out},
        p=num_processes,
        desc=f"Processing {ds_name} Labels",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--input_dir", type=str)
    parser.add_argument("-o", "--output_dir", type=str)
    parser.add_argument("--num_processes", type=int, default=16)
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    p = args.num_processes

    preprocess_cityscapes(input_dir, output_dir, p)
