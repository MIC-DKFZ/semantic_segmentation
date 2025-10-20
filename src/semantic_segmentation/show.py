import argparse

import hydra
from napari_data_inspection.dataset_inspection import run_dataset_inspection

from semantic_segmentation.modules.datamodule import BaseDataModule

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    args, overrides = parser.parse_known_args()
    split = "train"
    # --- Compose Hydra Config --- #
    hydra.initialize(config_path="../../config", version_base="1.3")
    cfg = hydra.compose(
        config_name="train",
        overrides=overrides,
        return_hydra_config=True,
    )

    datamodule = BaseDataModule(
        cfg.dataset,
        cfg.get("augmentation", {}),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    datamodule.setup(None)

    if split == "train":
        dataset = datamodule.train_dataset
    elif split == "val":
        dataset = datamodule.val_dataset
    elif split == "test":
        dataset = datamodule.test_dataset
    else:
        raise ValueError(f"{split} is not a valid split")

    print(f"Dataset {cfg.dataset.name} | Split {split} | Size = len {len(dataset)}")
    run_dataset_inspection(dataset)
