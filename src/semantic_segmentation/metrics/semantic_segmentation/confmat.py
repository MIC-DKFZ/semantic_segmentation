from typing import Any, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from torchmetrics import Metric
from torchmetrics.utilities.data import _bincount

plt.switch_backend("agg")


class ConfusionMatrix(Metric):
    """Confusion matrix for computing IoU or Dice."""

    full_state_update = False

    def __init__(self, num_classes: int, labels: List[str] = None) -> None:
        """Create an empty confusion matrix.

        Args:
            num_classes (int): number of classes inside the Dataset
            labels (List[str], optional): names of the labels in the dataset
        """
        super().__init__(dist_sync_on_step=False)
        self.num_classes = num_classes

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
            k = (gt >= 0) & (gt < n)
            inds = n * gt[k].to(torch.int64) + pred[k]
            # Using the torchmetrics implementation of bincount, since the torch one does not support deterministic behaviour
            confmat = _bincount(inds, minlength=n**2).reshape(
                n, n
            )  # torch.bincount(inds, minlength=n**2).reshape(n, n)
        self.mat += confmat.to(self.mat)

    def compute(self) -> Any:
        """No compute is done for Confusion Matrix."""
        pass

    def plot(self) -> Tuple[Any]:
        """
        save the raw and normalized confusion matrix (self.mat) as image/figure to tensorboard
        Adopted from: https://www.tensorflow.org/tensorboard/image_summaries

        Args:
            trainer(pl.Trainer): The trainer itself to access the logger and parameters like current epoch etc.

        Returns:
            Tuple[Any]: fig, ax
        """

        def mat_to_figure(mat: List[np.ndarray], name: List[str], normalized: [bool]) -> Tuple[Any]:
            """Matrix to plt figure.

            Args:
                mat (List[np.ndarray]): Confusion Matrix as np array of shape n x n, with n = number of classes
                name (List[str]): title of the image
                normalized ([bool]): if the matrix at the corresponding position is normalized for range of colorbar

            Returns:
                Figure: Visualization of the Confusion matrix
            """
            num_figures = len(name)
            figure, axes = plt.subplots(1, num_figures, figsize=(4 * num_figures, 4))

            for i in range(0, num_figures):
                ax = axes[i]
                cax = ax.imshow(mat[i], interpolation="nearest", cmap=plt.cm.viridis)
                ax.set_title(name[i])
                if normalized[i]:
                    cax.set_clim(0, 1)
                # ax.colorbar()
                figure.colorbar(cax, ax=ax)

                tick_marks = np.arange(len(self.labels))
                if len(self.labels) <= 50:
                    ax.set_xticks(tick_marks, self.labels, rotation=-45)
                    ax.set_yticks(tick_marks, self.labels)

                ax.set_ylabel("True label")
                ax.set_xlabel("Predicted label")
            plt.tight_layout()
            plt.close(figure)
            return figure, axes

        # Logging Confusion Matrix
        confmat = self.mat.detach().cpu().numpy()
        confmat_norm = np.around(
            confmat.astype("float") / confmat.sum(axis=1)[:, np.newaxis], decimals=2
        )

        # figure = mat_to_figure(confmat, "Confusion Matrix")
        return mat_to_figure(
            [confmat, confmat_norm],
            ["Confusion Matrix", "Confusion Matrix (normalized)"],
            [False, True],
        )
