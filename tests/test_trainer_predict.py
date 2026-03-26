from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from lightning import LightningDataModule, Trainer
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

pytest.importorskip("vidata")

from semantic_segmentation.lightning_utils.prediction_writer import PredictionWriter
from semantic_segmentation.modules.datamodule import zip_collate_fn
from semantic_segmentation.modules.utils import build_targetmodule
from semantic_segmentation.task import (
    MultiLabelSegmentationTorchManager,
    SemanticSegmentationTorchManager,
)
from tests.test_utils import DummyFileManager, DummyImageLoader

NUM_CLASSES = 4
IMAGE_HEIGHT = 32
IMAGE_WIDTH = 48
TARGET_SIZE = (IMAGE_HEIGHT, IMAGE_WIDTH)


class _DummyPredictDataset(Dataset):
    def __init__(self, length: int) -> None:
        self.image_file_manager = DummyFileManager(length=length)
        self.image_loader = DummyImageLoader(h=IMAGE_HEIGHT, w=IMAGE_WIDTH, c=3)

    def __len__(self) -> int:
        return len(self.image_file_manager)

    def __getitem__(self, idx: int):
        image_path = self.image_file_manager[idx]
        image, _ = self.image_loader(str(image_path))
        image_t = torch.from_numpy(np.asarray(image)).permute(2, 0, 1).float() / 255.0
        meta = {"file_name": Path(str(image_path)).stem}
        return image_t, meta


class _DummyPredictDataModule(LightningDataModule):
    def __init__(self, batch_size: int = 2) -> None:
        super().__init__()
        self.batch_size = batch_size

    def setup(self, stage: str | None = None) -> None:
        if stage in (None, "predict"):
            self.predict_dataset = _DummyPredictDataset(length=4)

    def predict_dataloader(self) -> DataLoader:
        return DataLoader(
            self.predict_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=zip_collate_fn,
        )


class _DummyOutputFileManager:
    def __init__(self, root: Path, file_type: str = ".png") -> None:
        self.root = root
        self.file_type = file_type

    def path_from_name(self, name: str) -> Path:
        return self.root / f"{name}{self.file_type}"


class _DummyLabelWriter:
    def __init__(self) -> None:
        self.written: dict[Path, np.ndarray] = {}

    def __call__(self, arr: np.ndarray, output_file: str | Path) -> None:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        np_arr = np.asarray(arr)
        self.written[output_path] = np_arr.copy()
        output_path.write_bytes(np_arr.tobytes())


def _targetmodule_cfg(use_tta: bool = False):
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
                "batch_size": {"train": 2, "val": 2, "test": 2},
                "num_classes": NUM_CLASSES,
                "target_size": TARGET_SIZE,
                "policy": "resize",
                "use_patch_inference": False,
                "use_tta": use_tta,
                "scales": [1.0],
                "h_flip": False,
                "v_flip": False,
            },
            "num_classes": NUM_CLASSES,
            "pretrained": False,
        }
    )


@pytest.mark.parametrize(
    ("task_name", "task_manager_cls"),
    [
        pytest.param(
            "semantic",
            SemanticSegmentationTorchManager,
            id="semantic-segmentation",
        ),
        pytest.param(
            "multilabel",
            MultiLabelSegmentationTorchManager,
            id="multilabel-segmentation",
        ),
    ],
)
def test_trainer_predict_with_prediction_writer_for_semantic_and_multilabel(
    task_name: str, task_manager_cls, tmp_path: Path
):
    model = build_targetmodule(_targetmodule_cfg())
    datamodule = _DummyPredictDataModule(batch_size=2)
    label_writer = _DummyLabelWriter()
    output_root = tmp_path / f"pred_{task_name}"
    prediction_writer = PredictionWriter(
        file_manager=_DummyOutputFileManager(output_root),
        label_writer=label_writer,
        task_manager=task_manager_cls(),
    )

    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_predict_batches=2,
        callbacks=[prediction_writer],
    )
    predictions = trainer.predict(model=model, datamodule=datamodule)

    assert len(predictions) == 2
    for batch_predictions in predictions:
        assert isinstance(batch_predictions, list)
        assert len(batch_predictions) == 2
        for pred in batch_predictions:
            assert list(pred.shape) == [NUM_CLASSES, IMAGE_HEIGHT, IMAGE_WIDTH]

    assert len(label_writer.written) == 4
    for output_path, arr in label_writer.written.items():
        assert output_path.exists()
        if task_name == "semantic":
            assert arr.shape == (IMAGE_HEIGHT, IMAGE_WIDTH)
            assert np.issubdtype(arr.dtype, np.uint8)
        else:
            assert arr.shape == (NUM_CLASSES, IMAGE_HEIGHT, IMAGE_WIDTH)
            assert np.issubdtype(arr.dtype, np.uint8)
            assert np.all((arr == 0) | (arr == 1))
