from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torchmetrics import Metric
from vidata import FileManager
from vidata.task_manager import (
    ImageManager,
    MultiLabelSegmentationManager,
    SemanticSegmentationManager,
)


class DummyModel(nn.Module):
    def __init__(
        self, num_classes: int, device: torch.device | None = None, *args, **kwargs
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=True),
            nn.ReLU(inplace=False),
            nn.Conv2d(16, num_classes, kernel_size=1, bias=True),
        )
        if device is not None:
            self.to(device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DummyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred: torch.Tensor, target: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if target.ndim == 3:
            target = target.unsqueeze(1).float()
        elif target.ndim == 4:
            target = target.float()
        else:
            target = target.reshape(pred.shape[0], 1, *pred.shape[-2:]).float()

        target = torch.nn.functional.interpolate(
            target, size=pred.shape[-2:], mode="nearest"
        ).expand_as(pred)
        return torch.mean((pred - target) ** 2)


class DummyMetric(Metric):
    def __init__(self, return_list: bool = False):
        super().__init__()
        self.return_list = return_list
        self.add_state("value_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        if target.ndim == 3:
            target = target.unsqueeze(1).float()
        elif target.ndim == 4:
            target = target.float()
        else:
            target = target.reshape(preds.shape[0], 1, *preds.shape[-2:]).float()

        target = torch.nn.functional.interpolate(
            target, size=preds.shape[-2:], mode="nearest"
        ).expand_as(preds)
        self.value_sum += torch.abs(preds - target).sum()
        self.count += torch.tensor(target.numel(), device=self.value_sum.device)

    def compute(self):
        value = self.value_sum / torch.clamp(self.count, min=1)
        if self.return_list:
            return torch.stack([value, value])
        return {"DummyMetric": value}


class DummyFileManager(FileManager):

    def __init__(self, length: int):
        self.length = length
        super().__init__(path="/tmp", file_type=".png")

    def collect_files(
        self, path: Path, file_type: str, pattern: str | None, recursive: bool = False
    ) -> list[Path]:
        return [
            Path(f"{path}/path_{np.random.randint(0, 1_000_000)}{file_type}")
            for _ in range(self.length)
        ]


class DummyImageLoader:
    def __init__(self, h: int = 126, w: int = 256, c: int = 3):
        self.h = h
        self.w = w
        self.c = c

    def __call__(self, path: str):
        return ImageManager.random((self.h, self.w, self.c), "int"), {"path": path}


class DummySemSegLoader:
    def __init__(self, h: int = 126, w: int = 256, classes: int = 7):
        self.h = h
        self.w = w
        self.classes = classes

    def __call__(self, path: str):
        return SemanticSegmentationManager.random((self.h, self.w), self.classes), {"path": path}


class DummyMultilabelLoader:
    def __init__(self, h: int = 126, w: int = 256, classes: int = 7):
        self.h = h
        self.w = w
        self.classes = classes

    def __call__(self, path: str):
        return MultiLabelSegmentationManager.random((self.h, self.w), self.classes), {"path": path}
