from typing import Any

import numpy as np
import torch
from torchmetrics import Metric


class ConfusionMatrix(Metric):
    """Per-class binary confusion matrix for multilabel segmentation.

    Matrix layout per class:
      [[TN, FP],
       [FN, TP]]
    """

    full_state_update = False

    def __init__(
        self,
        num_classes: int,
        labels: list[str] | None = None,
        threshold: float = 0.5,
        ignore_index: int | float | None = None,
    ) -> None:
        super().__init__(dist_sync_on_step=False)
        self.num_classes = num_classes
        self.threshold = threshold
        self.ignore_index = ignore_index

        if labels is not None:
            self.labels = labels
        else:
            self.labels = np.arange(self.num_classes).astype(str)

        self.add_state(
            "mat",
            default=torch.zeros((num_classes, 2, 2), dtype=torch.int64),
            dist_reduce_fx="sum",
        )

    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        """Update per-class binary confusion matrix.

        Args:
            pred: Predictions with shape [B, C, H, W]. Float logits/probs or binary values.
            gt: Ground-truth multilabel mask with shape [B, C, H, W].
        """
        if pred.ndim != 4 or gt.ndim != 4:
            raise ValueError(
                f"Expected pred/gt with shape [B,C,H,W], got pred={tuple(pred.shape)}, gt={tuple(gt.shape)}"
            )

        if pred.shape != gt.shape:
            raise ValueError(
                f"Expected pred and gt to have identical shape, got pred={tuple(pred.shape)}, gt={tuple(gt.shape)}"
            )

        if pred.is_floating_point():
            # Handle logits and probabilities.
            if pred.min() < 0 or pred.max() > 1:
                pred = pred.sigmoid()
            pred = pred >= self.threshold
        else:
            pred = pred > 0

        if self.ignore_index is None:
            valid = torch.ones_like(gt, dtype=torch.bool)
        else:
            valid = gt != self.ignore_index

        gt = gt >= self.threshold if gt.is_floating_point() else gt > 0

        pred = pred.reshape(pred.shape[0], pred.shape[1], -1)
        gt = gt.reshape(gt.shape[0], gt.shape[1], -1)
        valid = valid.reshape(valid.shape[0], valid.shape[1], -1)

        tp = (pred & gt & valid).sum(dim=(0, 2)).to(torch.int64)
        fp = (pred & (~gt) & valid).sum(dim=(0, 2)).to(torch.int64)
        fn = ((~pred) & gt & valid).sum(dim=(0, 2)).to(torch.int64)
        tn = ((~pred) & (~gt) & valid).sum(dim=(0, 2)).to(torch.int64)

        self.mat[:, 0, 0] += tn.to(self.mat.device)
        self.mat[:, 0, 1] += fp.to(self.mat.device)
        self.mat[:, 1, 0] += fn.to(self.mat.device)
        self.mat[:, 1, 1] += tp.to(self.mat.device)

    def compute(self) -> Any:
        return self.mat
