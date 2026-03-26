from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics import Metric
from torchmetrics.utilities.data import _bincount

plt.switch_backend("agg")


class ConfusionMatrix(Metric):
    """Confusion matrix for computing IoU or Dice."""

    full_state_update = False

    def __init__(
        self,
        num_classes: int,
        labels: list[str] | None = None,
        ignore_index: int | float | None = None,
    ) -> None:
        """Create an empty confusion matrix.

        Args:
            num_classes (int): number of classes inside the Dataset
            labels (List[str], optional): names of the labels in the dataset
        """
        super().__init__(dist_sync_on_step=False)
        self.num_classes = num_classes
        self.ignore_index = ignore_index

        if labels is not None:
            self.labels = labels
        else:
            self.labels = np.arange(self.num_classes).astype(str)

        self.add_state(
            "mat",
            default=torch.zeros((num_classes, num_classes), dtype=torch.int64),
            dist_reduce_fx="sum",
        )

    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        """Updating the Confusion Matrix(self.mat)

        Args:
            pred (torch.Tensor): prediction (softmax), with shape [batch_size, num_classes, height, width]
            gt (torch.Tensor): gt mask, with shape [batch_size, height, width]
        """
        if pred.is_floating_point():
            pred = pred.argmax(1)

        pred = pred.flatten()
        gt = gt.flatten()
        n = self.num_classes

        with torch.no_grad():
            # k = (gt >= 0) & (gt < n)
            if self.ignore_index is None:
                valid = torch.ones_like(gt, dtype=torch.bool)
            else:
                valid = gt != self.ignore_index
            inds = n * gt[valid].to(torch.int64) + pred[valid]
            # Using the torchmetrics implementation of bincount, since the torch one does not support deterministic behaviour
            confmat = _bincount(inds, minlength=n**2).reshape(
                n, n
            )  # torch.bincount(inds, minlength=n**2).reshape(n, n)
        self.mat += confmat.to(self.mat)

    def compute(self) -> Any:
        """No compute is done for Confusion Matrix."""
