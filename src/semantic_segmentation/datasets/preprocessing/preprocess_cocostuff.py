import argparse
import shutil
from pathlib import Path

import numpy as np
from vidata.io import load_image, save_image
from vidata.utils.multiprocess import multiprocess_iter

from semantic_segmentation.datasets.preprocessing.utils import get_file_names

REMOVED_CLASS_IDS = [12, 26, 29, 30, 45, 66, 68, 69, 71, 83, 91]
REMAINED_CLASS_IDS = [
    cls for cls in np.arange(0, 182) if cls + 1 not in REMOVED_CLASS_IDS
]  # Class ids are already reduced by 1 and between 0-181 and 255 already ignore index
label_mapping = {old: new for new, old in enumerate(REMAINED_CLASS_IDS)}


def process_label(file_in: str, file_out: str) -> None:
    """Process a single file."""
    mask, _ = load_image(file_in)
    mask_mapped = np.ones_like(mask, dtype=np.uint8) * 255
    for k, v in label_mapping.items():
        mask_mapped[mask == k] = v
    save_image(mask_mapped, file_out)


def preprocess_coco(input_dir, output_dir, num_processes):
    """Preprocess the cityscapes dataset by remapping the class ids into the 19 class format."""
    ds_name = "COCO_Stuff"
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) / ds_name

    len_train = 118287
    len_val = 5000

    # --- 1. Process Images --- #
    print(f"Preprocessed {ds_name} images will be stored in: {output_dir / 'images'}")
    path_train = input_dir / "train2017"
    path_val = input_dir / "val2017"
    pattern_train = None
    pattern_val = None
    ftype = ".jpg"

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
    print(f"Preprocessed {ds_name} labels will be stored in: {output_dir/'labels'}")
    path_train = input_dir / "stuffthingmaps_trainval2017" / "train2017"
    path_val = input_dir / "stuffthingmaps_trainval2017" / "val2017"
    pattern_train = None
    pattern_val = None
    ftype = ".png"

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

    preprocess_coco(input_dir, output_dir, p)
