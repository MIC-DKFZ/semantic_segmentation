import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from vidata.io import load_image, load_json, save_image
from vidata.utils.multiprocess import multiprocess_iter

from semantic_segmentation.datasets.preprocessing.utils import get_file_names

CLASSES = [
    "Crack",
    "ACrack",
    "Wetspot",
    "Efflorescence",
    "Rust",
    "Rockpocket",
    "Hollowareas",
    "Cavity",  #
    "Spalling",
    "Graffiti",
    "Weathering",
    "Restformwork",
    "ExposedRebars",
    "Bearing",
    "EJoint",
    "Drainage",
    "PEquipment",
    "JTape",
    "WConccor",
]
target_dict = dict(zip(CLASSES, range(len(CLASSES)), strict=False))


def process_image(file_in, file_out, target_size):
    img, _ = load_image(file_in)
    if target_size is not None:
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_LINEAR)
    save_image(img, file_out)


def process_label(file_in, file_out, target_size):

    data = load_json(file_in)
    target_mask = np.zeros((len(CLASSES), data["imageHeight"], data["imageWidth"]), dtype=np.uint8)

    for shape in data["shapes"]:
        target_img = Image.new("L", (data["imageWidth"], data["imageHeight"]), 0)
        target_index = target_dict[shape["label"]]

        polygon = [(x, y) for x, y in shape["points"]]  # list to tuple
        ImageDraw.Draw(target_img).polygon(polygon, outline=1, fill=1)

        target_mask[target_index] += np.array(target_img)

    if target_size is not None:
        target_mask = np.moveaxis(target_mask, 0, -1)
        target_mask = cv2.resize(target_mask, target_size, interpolation=cv2.INTER_NEAREST)
        target_mask = np.moveaxis(target_mask, -1, 0)

    # for i in range(0, len(CLASSES)):
    #     save_image(target_mask[i], file_out.replace(".png", f"_{i}.png"))
    save_image(target_mask, file_out)


def preprocess_dacl10k(input_dir, output_dir, num_processes):
    ds_name = "DACL10K"
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) / ds_name
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "labels.txt", "w") as f:
        for idx, name in enumerate(CLASSES):
            f.write(f"{idx}: {name}\n")

    target_size = (512, 512)

    len_train = 6935
    len_val = 975

    # --- 1. Process Images --- #

    path_train = input_dir / "images" / "train"
    path_val = input_dir / "images" / "validation"
    pattern_train = "*"
    pattern_val = "*"
    ftype = ".jpg"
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
        process_image,
        iterables={"file_in": files_in, "file_out": files_out},
        const={"target_size": target_size},
        p=num_processes,
        desc=f"Processing {ds_name} Images",
    )

    # --- 2. Process Labels --- #
    path_train = input_dir / "annotations" / "train"
    path_val = input_dir / "annotations" / "validation"
    pattern_train = "*"
    pattern_val = "*"
    ftype = ".json"
    print(f"Preprocessed {ds_name} labels will be stored in: {output_dir / 'labels'}")

    train_lbl_in, train_lbl_out = get_file_names(
        path_train, ftype, pattern_train, output_dir / "labels" / "train", len_train, ".png"
    )
    val_lbl_in, val_lbl_out = get_file_names(
        path_val, ftype, pattern_val, output_dir / "labels" / "val", len_val, ".png"
    )
    files_in = train_lbl_in + val_lbl_in
    files_out = train_lbl_out + val_lbl_out

    multiprocess_iter(
        process_label,
        iterables={"file_in": files_in, "file_out": files_out},
        const={"target_size": target_size},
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

    preprocess_dacl10k(input_dir, output_dir, p)
