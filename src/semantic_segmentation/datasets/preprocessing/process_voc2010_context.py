# import argparse
import argparse
import shutil
from pathlib import Path

import numpy as np

#
# import numpy as np
# import pyrootutils
import scipy.io
from vidata.io import save_image
from vidata.utils.multiprocess import multiprocess_iter

#
# pyrootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)
#
# from src.data.data_io.image_io import write_mask
# from src.utils.file_managment import collect_files, join, makedir
# from src.utils.multiprocessor import multiprocess_iter

CLASSES = (
    "background",
    "aeroplane",
    "bag",
    "bed",
    "bedclothes",
    "bench",
    "bicycle",
    "bird",
    "boat",
    "book",
    "bottle",
    "building",
    "bus",
    "cabinet",
    "car",
    "cat",
    "ceiling",
    "chair",
    "cloth",
    "computer",
    "cow",
    "cup",
    "curtain",
    "dog",
    "door",
    "fence",
    "floor",
    "flower",
    "food",
    "grass",
    "ground",
    "horse",
    "keyboard",
    "light",
    "motorbike",
    "mountain",
    "mouse",
    "person",
    "plate",
    "platform",
    "pottedplant",
    "road",
    "rock",
    "sheep",
    "shelves",
    "sidewalk",
    "sign",
    "sky",
    "snow",
    "sofa",
    "table",
    "track",
    "train",
    "tree",
    "truck",
    "tvmonitor",
    "wall",
    "water",
    "window",
    "wood",
)

mapping = np.array(
    [
        0,
        2,
        9,
        18,
        19,
        22,
        23,
        25,
        31,
        33,
        34,
        44,
        45,
        46,
        59,
        65,
        68,
        72,
        80,
        85,
        98,
        104,
        105,
        113,
        115,
        144,
        158,
        159,
        162,
        187,
        189,
        207,
        220,
        232,
        258,
        259,
        260,
        284,
        295,
        296,
        308,
        324,
        326,
        347,
        349,
        354,
        355,
        360,
        366,
        368,
        397,
        415,
        416,
        420,
        424,
        427,
        440,
        445,
        454,
        458,
    ]
)


def process_case(file_in: str, file_out: str) -> None:
    """Process a single file."""
    mat = scipy.io.loadmat(file_in)["LabelMap"]
    mask = np.zeros(mat.shape, dtype=np.uint8)
    for value in np.unique(mat):
        vmap = np.where(mapping == value)[0]
        if vmap.size > 0:
            mask[mat == value] = vmap
    mask = mask - 1

    save_image(mask.astype(np.uint8), file_out)


#
#
# if __name__ == "__main__":
#     """
#     download from http://host.robots.ox.ac.uk/pascal/VOC/voc2010/index.html#devkit.
#     Filter the relevant classes and set all not set pixels to 255
#     """
#     parser = argparse.ArgumentParser()
#     parser.add_argument("data_path", type=str)
#     parser.add_argument("--num_processes", type=int, default=8)
#     args = parser.parse_args()
#
#     root = args.data_path
#     p = args.num_processes
#
#     makedir(join(root, "Annotations", "train"))
#     makedir(join(root, "Annotations", "val"))
#     makedir(join(root, "Images", "train"))
#     makedir(join(root, "Images", "val"))
#
#     label_files = collect_files(join(root, "trainval", "trainval"), postfix=".mat")
#
#     with open(
#         join(
#             root,
#             "VOCtrainval_03-May-2010",
#             "VOCdevkit",
#             "VOC2010",
#             "ImageSets",
#             "Main",
#             "train.txt",
#         )
#     ) as file:
#         train = file.readlines()
#         train = [line.rstrip() for line in train]
#     with open(
#         join(
#             root,
#             "VOCtrainval_03-May-2010",
#             "VOCdevkit",
#             "VOC2010",
#             "ImageSets",
#             "Main",
#             "val.txt",
#         )
#     ) as file:
#         val = file.readlines()
#         val = [line.rstrip() for line in val]
#
#     print("## Convert Annotation Data ##")
#     for split, files in zip(["train", "val"], [train, val]):
#         label_dir = join(root, "trainval", "trainval")
#         input_files = [join(label_dir, file + ".mat") for file in files]
#         output_files = [join(root, "Annotations", split, file + ".png") for file in files]
#
#         multiprocess_iter(
#             process_case,
#             iterables={"input_file": input_files, "output_file": output_files},
#             p=p,
#             desc=f"Processing labels: {split}",
#         )
#
#     print("## Copy Image Data ##")
#     for split, files in zip(["train", "val"], [train, val]):
#         image_dir = join(root, "VOCtrainval_03-May-2010", "VOCdevkit", "VOC2010", "JPEGImages")
#         input_files = [join(image_dir, file + ".jpg") for file in files]
#         output_files = [join(root, "Images", split, file + ".jpg") for file in files]
#
#         multiprocess_iter(
#             shutil.copy,
#             iterables={"src": input_files, "dst": output_files},
#             p=p,
#             desc=f"Processing images: {split}",
#         )


def preprocess_pascal_voc(input_dir, output_dir, num_processes):
    """Preprocess the cityscapes dataset by remapping the class ids into the 19 class format."""
    ds_name = "PASCAL_VOC2010"
    input_dir = Path(input_dir)
    output_dir = Path(output_dir) / ds_name
    (output_dir / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "labels" / "val").mkdir(parents=True, exist_ok=True)
    (output_dir / "images" / "train").mkdir(parents=True, exist_ok=True)
    (output_dir / "images" / "val").mkdir(parents=True, exist_ok=True)

    # Get Splits
    splits_dir = (
        input_dir / "VOCtrainval_03-May-2010" / "VOCdevkit" / "VOC2010" / "ImageSets" / "Main"
    )
    with open(splits_dir / "train.txt") as file:
        train_files = file.readlines()
        train_files = [line.rstrip() for line in train_files]
    with open(splits_dir / "val.txt") as file:
        val_files = file.readlines()
        val_files = [line.rstrip() for line in val_files]

    # --- 1. Process Images --- #
    print(f"Preprocessed {ds_name} images will be stored in: {output_dir / 'images'}")
    image_dir = input_dir / "VOCtrainval_03-May-2010" / "VOCdevkit" / "VOC2010" / "JPEGImages"
    train_img_in = [image_dir / (fname + ".jpg") for fname in train_files]
    train_img_out = [output_dir / "images" / "train" / (fname + ".jpg") for fname in train_files]

    val_img_in = [image_dir / (fname + ".jpg") for fname in val_files]
    val_img_out = [output_dir / "images" / "val" / (fname + ".jpg") for fname in val_files]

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
    label_dir = input_dir / "trainval" / "trainval"
    train_lbl_in = [label_dir / (fname + ".mat") for fname in train_files]
    train_lbl_out = [output_dir / "labels" / "train" / (fname + ".png") for fname in train_files]

    val_lbl_in = [label_dir / (fname + ".mat") for fname in val_files]
    val_lbl_out = [output_dir / "labels" / "val" / (fname + ".png") for fname in val_files]

    files_in = train_lbl_in + val_lbl_in
    files_out = train_lbl_out + val_lbl_out

    multiprocess_iter(
        process_case,
        iterables={"file_in": files_in, "file_out": files_out},
        p=p,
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

    preprocess_pascal_voc(input_dir, output_dir, p)
