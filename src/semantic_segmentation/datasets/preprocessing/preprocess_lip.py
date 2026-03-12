import argparse
import shutil
from pathlib import Path

from vidata.utils.multiprocess import multiprocess_iter

from semantic_segmentation.datasets.preprocessing.utils import get_file_names

# fmt: off
CLASSES = ['Background','Hat', 'Hair', 'Glove', 'Sunglasses', 'UpperClothes', 'Dress', 'Coat', 'Socks', 'Pants',
           'Jumpsuits', 'Scarf', 'Skirt', 'Face', 'Left-arm', 'Right-arm', 'Left-leg', 'Right-leg',
           'Left-shoe', 'Right-shoe']
# fmt: on


def preprocess_lip(input_dir, output_dir, num_processes):
    """Preprocess the cityscapes dataset by remapping the class ids into the 19 class format."""
    ds_name = "LIP"
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) / ds_name
    output_dir.mkdir(parents=True, exist_ok=True)

    len_train = 30462
    len_val = 10000

    with open(output_dir / "labels.txt", "w") as f:
        for idx, name in enumerate(CLASSES):
            f.write(f"{idx}: {name}\n")

    # --- 1. Process Images --- #
    print(f"Preprocessed {ds_name} images will be stored in: {output_dir / 'images'}")

    path_train = input_dir / "TrainVal_images" / "TrainVal_images" / "train_images"
    path_val = input_dir / "TrainVal_images" / "TrainVal_images" / "val_images"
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

    path_train = (
        input_dir
        / "TrainVal_parsing_annotations"
        / "TrainVal_parsing_annotations"
        / "train_segmentations"
    )
    path_val = (
        input_dir
        / "TrainVal_parsing_annotations"
        / "TrainVal_parsing_annotations"
        / "val_segmentations"
    )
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
        shutil.copy,
        iterables={"src": files_in, "dst": files_out},
        # reduce_class_id,
        # iterables={"file_in": files_in, "file_out": files_out},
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

    preprocess_lip(input_dir, output_dir, p)
