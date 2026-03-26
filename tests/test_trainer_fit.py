from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from lightning import LightningDataModule, Trainer
from lightning.pytorch.loggers import TensorBoardLogger
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from semantic_segmentation.lightning_utils.checkpointing import ReducedModelCheckpoint
from semantic_segmentation.modules.datamodule import zip_collate_fn
from semantic_segmentation.modules.utils import build_targetmodule
from tests.test_utils import (
    DummyFileManager,
    DummyImageLoader,
    DummyMultilabelLoader,
    DummySemSegLoader,
)

NUM_CLASSES = 4
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 48
Target_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)


class _DummySegmentationDataset(Dataset):
    def __init__(self, length: int, label_loader) -> None:
        self.image_file_manager = DummyFileManager(length=length)
        self.label_file_manager = DummyFileManager(length=length)
        self.image_loader = DummyImageLoader(h=IMAGE_HEIGHT, w=IMAGE_WIDTH, c=3)
        self.label_loader = label_loader

    def __len__(self) -> int:
        return len(self.image_file_manager)

    def __getitem__(self, idx: int):
        image_path = self.image_file_manager[idx]
        label_path = self.label_file_manager[idx]

        image, _ = self.image_loader(str(image_path))
        label, _ = self.label_loader(str(label_path))

        image_t = torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float() / 255.0
        label_t = torch.from_numpy(np.asarray(label)).long()

        meta = {
            "file_name": Path(str(image_path)).stem,
            "label_name": Path(str(label_path)).stem,
        }
        return image_t, label_t, meta


class _DummyDataModule(LightningDataModule):
    def __init__(self, label_loader_cls, batch_size: int = 2) -> None:
        super().__init__()
        self.label_loader_cls = label_loader_cls
        self.batch_size = batch_size

    def setup(self, stage: str | None = None) -> None:
        label_loader = self.label_loader_cls(h=IMAGE_HEIGHT, w=IMAGE_WIDTH, classes=NUM_CLASSES)
        self.train_dataset = _DummySegmentationDataset(length=8, label_loader=label_loader)
        self.val_dataset = _DummySegmentationDataset(length=4, label_loader=label_loader)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=0,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=zip_collate_fn,
        )


def _targetmodule_cfg():
    return OmegaConf.create(
        {
            "model": {
                "init": {
                    "_target_": "tests.test_utils.DummyModel",
                    "num_classes": NUM_CLASSES,
                }
            },
            "optimizer": {
                "_target_": "torch.optim.SGD",
                "lr": 0.01,
                "momentum": 0.0,
                "weight_decay": 0.0,
            },
            "lr_scheduler": None,
            "loss": {
                "DummyLoss": {
                    "_target_": "tests.test_utils.DummyLoss",
                }
            },
            "metric": {
                "target_metric": "DummyMetric",
                "target_interval": "epoch",
                "mode": "max",
                "on_train": False,
                "DummyMetric": {
                    "_target_": "tests.test_utils.DummyMetric",
                },
            },
            "inference": {
                "mode": "batch_parallel",
                "transform": {
                    "_target_": "albumentations.Compose",
                    "transforms": [{"_target_": "albumentations.pytorch.ToTensorV2"}],
                },
                "batch_size": {"train": 2, "val": 2, "test": 2},
                "num_classes": NUM_CLASSES,
                "target_size": Target_SIZE,
                "policy": "resize",
                "use_patch_inference": True,
                "use_tta": True,
                "scales": [0.5, 1, 2],
                "h_flip": True,
                "v_flip": True,
            },
            "num_classes": NUM_CLASSES,
            "pretrained": False,
        }
    )


@pytest.mark.parametrize(
    ("task_name", "label_loader_cls"),
    [
        pytest.param("semantic", DummySemSegLoader, id="semantic-segmentation"),
        pytest.param("multilabel", DummyMultilabelLoader, id="multilabel-segmentation"),
    ],
)
def test_trainer_fit_runs_for_semantic_and_multilabel(task_name: str, label_loader_cls, tmp_path):
    model = build_targetmodule(_targetmodule_cfg())
    datamodule = _DummyDataModule(label_loader_cls=label_loader_cls, batch_size=2)
    # logger = CSVLogger(save_dir=str(tmp_path), name=f"fit_{task_name}")

    # callbacks: list[Callback] = [LearningRateMonitor(logging_interval="step")]
    metric_key = "DummyMetric"
    ckpt = ReducedModelCheckpoint(
        save_top_k=1,
        save_last=True,
        monitor=f"metric/{metric_key}_epoch",
        filename=f"best_epoch{{epoch:03d}}_{metric_key}_{{metric/{metric_key}:.3f}}",
        reduce_after_fit=True,
        mode="max",
        auto_insert_metric_name=False,
    )

    logger = TensorBoardLogger(save_dir=str(tmp_path), name="", version="", default_hp_metric=True)

    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=2,
        limit_test_batches=2,
        logger=logger,
        log_every_n_steps=1,
        callbacks=[ckpt],
    )
    trainer.fit(model=model, datamodule=datamodule)

    assert trainer.global_step >= 1
    assert "metric/DummyMetric_epoch" in trainer.logged_metrics
    assert "metric/DummyMetric_epoch_best" in trainer.logged_metrics

    trainer.test(model=model, dataloaders=datamodule.test_dataloader())
