from typing import Union

import cv2
import hydra
import numpy as np
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset

from semantic_segmentation.lightning_utils.logging import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)

cv2.setNumThreads(0)


class BaseDataModule(LightningDataModule):
    def __init__(
        self,
        dataset: DictConfig,
        augmentation: DictConfig,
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

    def _build_dataset(self, split: str) -> Dataset:
        """Instantiate a dataset for a given split using Hydra config.

        Args:
            split: One of "train", "val", "test", "predict".

        Returns:
            Instantiated PyTorch Dataset.
        """
        aug_cfg = self.augmentation.get(split, None)
        augmentation = hydra.utils.instantiate(aug_cfg)
        return hydra.utils.instantiate(self.dataset, augmentation=augmentation, split=split)

    def setup(self, stage: str | None = None) -> None:

        if stage in (None, "fit"):
            self.train_dataset = self._build_dataset("train")
            log.info(
                f"Train Dataset - Size: {len(self.train_dataset)} - Batch Size: {self.batch_size_train} - Steps per Epoch: {len(self.train_dataset)//self.batch_size_train}"
            )

        if stage in (None, "fit", "validate"):
            self.val_dataset = self._build_dataset("val")
            log.info(
                f"Validation Dataset - Size: {len(self.val_dataset)} - Batch Size: {self.batch_size_val} - Steps per Epoch: {int(np.ceil(len(self.val_dataset) / self.batch_size_val))}"
            )

        if stage in (None, "test"):
            self.test_dataset = self._build_dataset("test")
            log.info(
                f"Test Dataset - Size: {len(self.test_dataset)} - Batch Size: {self.batch_size_test} - Steps per Epoch: {int(np.ceil(len(self.test_dataset) / self.batch_size_test))}"
            )

        if stage in (None, "predict"):
            aug_cfg = self.augmentation.get("test", None)
            augmentation = hydra.utils.instantiate(aug_cfg)
            self.predict_dataset = hydra.utils.instantiate(
                self.dataset, augmentation=augmentation, split="predict"
            )
            log.info(
                f"Prediction Dataset - Size: {len(self.predict_dataset)} - Batch Size: {self.batch_size_test} - Steps: {int(np.ceil(len(self.predict_dataset) / self.batch_size_test))}"
            )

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
        return DataLoader(
            self.test_dataset,
            pin_memory=True,
            batch_size=self.batch_size_test,
            num_workers=self.num_workers,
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
