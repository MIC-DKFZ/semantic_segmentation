from pathlib import Path
from typing import Union

import hydra
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from vidata import ConfigManager, LayerConfigManager

from semantic_segmentation.datasets.base_dataset import BaseDataset
from semantic_segmentation.datasets.eval_dataset import EvalDataset
from semantic_segmentation.datasets.sampling_dataset import SamplingDataset
from semantic_segmentation.lightning_utils.logging import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


class BaseDataModule(LightningDataModule):
    def __init__(
        self,
        dataset: DictConfig,
        augmentation: DictConfig,
        training: DictConfig,
        batch_size: Union[int, DictConfig],
        num_workers: int,
    ) -> None:
        """Initialize the datamodule.

        Args:
            dataset: Hydra config specifying the dataset class and params.
            augmentation: Hydra config for per-split augmentations.
            batch_size: Either a single int or DictConfig with per-split values.
            num_workers: Number of workers for all dataloaders.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.dataset = dataset
        self.augmentation = augmentation
        self.training = training

        self.batch_size_train = self._get_batch_size(batch_size, "train", batch_size)
        self.batch_size_val = self._get_batch_size(batch_size, "val", self.batch_size_train)
        self.batch_size_test = self._get_batch_size(batch_size, "test", self.batch_size_train)

        self.num_workers = num_workers

    def _get_batch_size(self, cfg: Union[int, DictConfig], key: str, fallback: int) -> int:
        """Retrieve split-specific batch size if available.

        Args:
            cfg: Either a global int or DictConfig with 'train', 'val', etc.
            key: Split name (e.g., "train", "val").
            fallback: Fallback batch size if `key` is missing.

        Returns:
            Batch size for the given split.
        """
        return cfg.get(key, fallback) if isinstance(cfg, DictConfig) else cfg

    def _build_dataset(
        self,
        dataset_cls,
        image_layer: LayerConfigManager,
        label_layer: LayerConfigManager,
        split: str,
        fold: int | None = None,
        *args,
        **kwargs,
    ) -> Dataset:
        """Instantiate a dataset for a given split using Hydra config.

        Args:
            split: One of "train", "val", "test", "predict".

        Returns:
            Instantiated PyTorch Dataset.
        """
        aug_cfg = self.augmentation.get(split, None)
        augmentation = hydra.utils.instantiate(aug_cfg)

        img_fm = image_layer.file_manager(split, fold)
        lbl_fm = label_layer.file_manager(split, fold)

        img_lo = image_layer.data_loader()
        lbl_lo = label_layer.data_loader()
        # return BaseDataset(img_fm, lbl_fm, img_lo, lbl_lo, transforms=augmentation)
        return dataset_cls(img_fm, lbl_fm, img_lo, lbl_lo, *args, transforms=augmentation, **kwargs)

    def setup(self, stage: str | None = None, force=False) -> None:
        dataset_cm = ConfigManager(self.dataset)
        image_layer = dataset_cm["Images"]
        label_layer = dataset_cm["Labels"]

        dataset_cls: Dataset
        if stage in (None, "train", "fit") and (not hasattr(self, "train_dataset") or force):
            if self.training.get("sampling"):
                dataset_cls = SamplingDataset
                args = {
                    "random_sampling": self.training.get("random_sampling"),
                    "num_sampling_points": self.training.get("num_sampling_points", 10000),
                    "sampling_dir": Path(dataset_cm.config.root_data) / "sampling_data",
                    "ignore_index": label_layer.ignore_index,
                    "ignore_bg": label_layer.ignore_bg,
                }
            else:
                dataset_cls = BaseDataset
                args = {}

            num_steps = self.training.get("num_steps").get("train")
            args["num_samples"] = (
                num_steps * self.batch_size_train if num_steps is not None else num_steps
            )

            self.train_dataset = self._build_dataset(
                dataset_cls, image_layer, label_layer, "train", **args
            )

        if stage in (None, "fit", "val", "validate") and (
            not hasattr(self, "val_dataset") or force
        ):
            if self.training.get("pseudo_validation"):
                dataset_cls = SamplingDataset
                args = {
                    "random_sampling": 0,
                    "sampling_dir": Path(dataset_cm.config.root_data) / "sampling_data",
                    "ignore_index": label_layer.ignore_index,
                    "ignore_bg": label_layer.ignore_bg,
                }
            else:
                dataset_cls = BaseDataset
                args = {}

            num_steps = self.training.get("num_steps").get("val")
            args["num_samples"] = (
                num_steps * self.batch_size_val if num_steps is not None else num_steps
            )

            self.val_dataset = self._build_dataset(
                dataset_cls, image_layer, label_layer, "val", **args
            )

        if stage in (None, "test"):
            img_fm = image_layer.file_manager(split="test")
            lbl_fm = label_layer.file_manager(split="test")

            img_lo = image_layer.data_loader()
            lbl_lo = label_layer.data_loader()
            self.test_dataset = EvalDataset(img_fm, lbl_fm, img_lo, lbl_lo)
            # self.test_dataset = self._build_dataset(BaseDataset, image_layer, label_layer, "test")

        if stage in (None, "predict"):
            pass  # TODO
            # aug_cfg = self.augmentation.get("test", None)
            # augmentation = hydra.utils.instantiate(aug_cfg)
            # self.predict_dataset = hydra.utils.instantiate(
            #     self.dataset, augmentation=augmentation, split="predict"
            # )
            # log.info(
            #     f"Prediction Dataset - Size: {len(self.predict_dataset)} - Batch Size: {self.batch_size_test} - Steps: {int(np.ceil(len(self.predict_dataset) / self.batch_size_test))}"
            # )

    def train_dataloader(self) -> DataLoader:
        """Train Dataloader."""
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            batch_size=self.batch_size_train,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        """Validation Dataloader."""
        return DataLoader(
            self.val_dataset,
            pin_memory=True,
            batch_size=self.batch_size_val,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader:
        """Test Dataloader."""

        return self.test_dataset

        def no_collate(batch):
            return batch

        return DataLoader(
            self.test_dataset,
            pin_memory=True,
            batch_size=4,  # 1,  # self.batch_size_test,
            num_workers=self.num_workers,
            collate_fn=no_collate,
            persistent_workers=self.num_workers > 0,
        )

    def predict_dataloader(self) -> DataLoader:
        """Test Dataloader."""
        return DataLoader(
            self.predict_dataset,
            pin_memory=True,
            batch_size=self.batch_size_test,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )
