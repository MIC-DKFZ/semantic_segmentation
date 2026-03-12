from pathlib import Path
from typing import Union

import hydra
from lightning import LightningDataModule
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset
from vidata import ConfigManager, LayerConfigManager

from semantic_segmentation.datasets.base_dataset import BaseDataset
from semantic_segmentation.datasets.inference_dataset import PredictDataset
from semantic_segmentation.datasets.sampling_dataset import SamplingDataset
from semantic_segmentation.lightning_utils.logging import RankedLogger

log = RankedLogger(__name__, rank_zero_only=True)


def zip_collate_fn(batch):
    """Collates a batch of data by zipping elements across the batch."""
    return tuple(zip(*batch, strict=False))


class BaseDataModule(LightningDataModule):

    def __init__(
        self,
        dataset: DictConfig,
        augmentation: DictConfig,
        training: DictConfig,
        inference: DictConfig,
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
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.inference = inference

        self.batch_parallel: bool = inference.mode == "batch_parallel"
        self.num_devices: int = 1
        self.accumulate_grad_batches: int = 1

    def set_num_devices(self, num_devices: int) -> None:
        self.num_devices = num_devices

    def set_accumulate_grad_batches(self, accumulate_grad_batches: int) -> None:
        self.accumulate_grad_batches = accumulate_grad_batches

    def effective_batch_size(self, stage):
        if isinstance(self.batch_size, DictConfig):
            if stage in self.batch_size:
                bs = self.batch_size[stage]
            else:
                bs = list(self.batch_size.values())[0]
        else:
            bs = self.batch_size
        if not isinstance(bs, int) or bs <= 0:
            raise ValueError(f"Invalid batch size {bs!r} for stage='{stage}'")
        return bs

    def per_device_batch_size(self, stage):
        bs = self.effective_batch_size(stage)
        if bs % self.num_devices != 0:
            raise ValueError(
                f"Global batch size {bs} ({stage}) is not divisible by num_devices={self.num_devices}"
            )

        return bs // self.num_devices

    def dataloader_batch_size(self, stage):
        bs_device = self.per_device_batch_size(stage)
        if stage == "train":
            if bs_device % self.accumulate_grad_batches != 0:
                raise ValueError(
                    f"Per-device batch size {bs_device} is not divisible by "
                    f"accumulate_grad_batches={self.accumulate_grad_batches}"
                )
            return bs_device // self.accumulate_grad_batches
        else:
            return bs_device

    def _build_dataset(
        self,
        dataset_cls,
        image_layer: LayerConfigManager,
        label_layer: LayerConfigManager,
        aug_cfg: DictConfig,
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
        augmentation = hydra.utils.instantiate(aug_cfg)

        img_fm = image_layer.file_manager(split, fold)
        lbl_fm = label_layer.file_manager(split, fold)

        img_lo = image_layer.data_loader()
        lbl_lo = label_layer.data_loader()

        lbl_tm = label_layer.task_manager()

        num_steps = self.training.get("num_steps").get(split)
        if num_steps is not None:
            kwargs["num_samples"] = num_steps * self.effective_batch_size(split)  # [split]

        return dataset_cls(
            img_fm, lbl_fm, img_lo, lbl_lo, lbl_tm, *args, transforms=augmentation, **kwargs
        )

    def setup(self, stage: str | None = None, force=False) -> None:
        if stage != "predict":
            dataset_cm = ConfigManager(self.dataset)
            image_layer = dataset_cm["Images"]
            label_layer = dataset_cm["Labels"]

        def sampling_cfg():
            return SamplingDataset, {
                "random_sampling": self.training.get("random_sampling"),
                "num_sampling_points": self.training.get("num_sampling_points", 10000),
                "sampling_dir": Path(dataset_cm.config.root_data) / "sampling_data",
                "ignore_index": label_layer.ignore_index,
                "ignore_bg": label_layer.ignore_bg,
            }

        def base_cfg():
            return BaseDataset, {}

        dataset_cls: Dataset
        # --- Training --- #
        if stage in (None, "train", "fit") and (not hasattr(self, "train_dataset") or force):
            if self.training.get("sampling"):
                dataset_cls, args = sampling_cfg()
            else:
                dataset_cls, args = base_cfg()

            aug_cfg = self.augmentation.get("train")
            self.train_dataset = self._build_dataset(
                dataset_cls, image_layer, label_layer, aug_cfg, "train", **args
            )

        # --- Validation --- #
        if stage in (None, "fit", "val", "validate") and (
            not hasattr(self, "val_dataset") or force
        ):
            if self.training.get("pseudo_validation"):
                dataset_cls, args = sampling_cfg()
                args["random_sampling"] = 0
            else:
                dataset_cls, args = base_cfg()

            aug_cfg = self.augmentation.get("val")
            self.val_dataset = self._build_dataset(
                dataset_cls, image_layer, label_layer, aug_cfg, "val", **args
            )

        # --- Test ---#
        if stage in (None, "test"):
            dataset_cls, args = base_cfg()

            aug_cfg = self.augmentation.get("test", None) if self.batch_parallel else None
            self.test_dataset = self._build_dataset(
                dataset_cls, image_layer, label_layer, aug_cfg, "test", **args
            )

        # --- Inference --- #
        if stage in (None, "predict"):
            lcm = LayerConfigManager(layer_config=self.inference.input, strict=False)
            fm = lcm.file_manager()
            data_lo = lcm.data_loader()

            aug_cfg = self.inference.get("transform", None) if self.batch_parallel else None
            transforms = hydra.utils.instantiate(aug_cfg) if aug_cfg is not None else None

            self.predict_dataset = PredictDataset(fm, data_lo, transforms)

    def train_dataloader(self) -> DataLoader:
        """Train Dataloader."""
        return DataLoader(
            self.train_dataset,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            batch_size=self.dataloader_batch_size("train"),
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def val_dataloader(self) -> DataLoader:
        """Validation Dataloader."""
        return DataLoader(
            self.val_dataset,
            pin_memory=True,
            batch_size=self.dataloader_batch_size("val"),
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
        )

    def test_dataloader(self) -> DataLoader | Dataset:
        """Test Dataloader."""
        if self.batch_parallel:
            return DataLoader(
                self.test_dataset,
                pin_memory=True,
                batch_size=self.dataloader_batch_size("test"),
                num_workers=self.num_workers,
                collate_fn=zip_collate_fn,
                persistent_workers=self.num_workers > 0,
            )
        else:
            return self.test_dataset

    def predict_dataloader(self) -> DataLoader:
        """Predict Dataloader."""
        if self.batch_parallel:
            return DataLoader(
                self.predict_dataset,
                pin_memory=True,
                batch_size=self.dataloader_batch_size("test"),
                num_workers=self.num_workers,
                collate_fn=zip_collate_fn,
                persistent_workers=self.num_workers > 0,
            )
        else:
            return self.predict_dataset
