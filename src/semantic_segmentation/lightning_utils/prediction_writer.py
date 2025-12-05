from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import BasePredictionWriter
from vidata import FileManager
from vidata.loaders import BaseLoader
from vidata.task_manager import TaskManager


class PredictionWriter(BasePredictionWriter):

    def __init__(
        self,
        output_dir: Path | str,
        file_manager: FileManager,
        label_writer: BaseLoader,
        task_manager: TaskManager,
        write_interval: str = "batch",
    ) -> None:
        super().__init__(write_interval)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.label_wr = label_writer
        self.file_manager = file_manager
        self.task_manager = task_manager

    def write_on_batch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
        prediction: Any,
        batch_indices: Sequence[int] | None,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int,
    ) -> None:
        _, meta = batch

        for pred, m in zip(prediction, meta, strict=False):
            pred = pred.detach().cpu()
            pred = self.task_manager.reduce(pred)
            output_file = self.file_manager.path_from_name(m["file_name"])
            self.label_wr(np.array(pred).astype(np.uint8), output_file)
