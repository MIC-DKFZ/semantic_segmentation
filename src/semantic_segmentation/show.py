import argparse

import hydra
from napari_data_inspection.dataset_inspection import run_dataset_inspection

from semantic_segmentation.modules.datamodule import BaseDataModule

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

    datamodule = BaseDataModule(
        cfg.dataset,
        cfg.get("augmentation", {}) if not no_aug else {},
        cfg.get("training", {}),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    datamodule.setup(split)

    if split == "train":
        dataset = datamodule.train_dataset
    elif split == "val":
        dataset = datamodule.val_dataset
    elif split == "test":
        dataset = datamodule.test_dataset
    else:
        raise ValueError(f"{split} is not a valid split")

    print(f"Dataset {cfg.dataset.name} | Split {split} | Size = len {len(dataset)}")
    if hasattr(dataset, "transforms"):
        print("Transforms", dataset.transforms)
    run_dataset_inspection(dataset, channel_first=not no_aug, bg_class=cfg.get("ignore_index", 0))
