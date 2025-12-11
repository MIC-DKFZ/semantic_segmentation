import argparse

import hydra

# from napari_data_inspection.dataset_inspection import run_dataset_inspection
from napari_data_inspection.dataset_inspection.dataset_widget import run_dataset_inspection

from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.utils import build_datamodule

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--split", type=str, choices=["train", "val", "test"], default="train", help="Dataset split"
    )
    parser.add_argument("--fold", type=int, default=0, help="Cross-validation fold")
    parser.add_argument("--no_aug", action="store_true", help="Disable augmentations")
    args, overrides = parser.parse_known_args()
    split = args.split
    no_aug = args.no_aug

    # --- Compose Hydra Config --- #
    hydra.initialize(config_path="../../config", version_base="1.3")
    cfg = hydra.compose(
        config_name="train",
        overrides=overrides,
        return_hydra_config=True,
    )
    datamodule: BaseDataModule = build_datamodule(cfg)
    datamodule.setup(split)

    if split == "train":
        dataset = datamodule.train_dataset
    elif split == "val":
        dataset = datamodule.val_dataset
    elif split == "test":
        dataset = datamodule.test_dataset
    else:
        raise ValueError(f"{split} is not a valid split")
    if no_aug:
        dataset.transforms = None
    print(f"Dataset {cfg.dataset.name} | Split {split} | Size = len {len(dataset)}")
    if hasattr(dataset, "transforms"):
        print("Transforms", dataset.transforms)
    run_dataset_inspection(dataset, channel_first=not no_aug, bg_class=cfg.get("ignore_index", 0))
