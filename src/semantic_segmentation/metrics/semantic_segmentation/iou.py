from typing import Dict, Union

import torch

from semantic_segmentation.metrics.semantic_segmentation.confmat import ConfusionMatrix


class IoU(ConfusionMatrix):
    """IoU metric for semantic segmentation."""

    def __init__(
        self,
        per_class: bool = False,
        name: str = "IoU",
        replace_nan: bool = True,
        ignore_bg: bool = False,
        **kwargs,
    ):
        """Init the IoU Class as subclass of ConfusionMatrix.

        Args:
            per_class (bool): If False the mean IoU over the classes is returned. If True additionally the IoU for each class is returned
            name (str): Name of the metric, used as prefix for logging the class scores
            ignore_bg (bool): if index 0 should be ignored
            **kwargs: arguments passed to the super class (ConfusionMatrix)
        """

        super().__init__(**kwargs)

        self.per_class = per_class
        self.name = name
        self.replace_nan = replace_nan
        self.ignore_bg = ignore_bg

    def get_iou_from_mat(self, confmat: torch.Tensor) -> torch.Tensor:
        """Computing the IoU from a confusion matrix (class wise)

        Args:
            confmat (torch.Tensor):

        Returns:
            torch.Tensor: IoU
        """
        intersection = confmat.diag()
        IoU = intersection / (confmat.sum(1) + confmat.sum(0) - intersection)

        # for using a ignore class
        # if self.ignore_class is not None and 0 <= self.ignore_class < self.num_classes:
        #    IoU = torch.cat((IoU[: self.ignore_class], IoU[self.ignore_class + 1 :]))

        return IoU

    def compute(self) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """Compute the IoU from the confusion matrix. Depended on initialization return mean IoU and
        IoU per class or only mean IoU.

        Returns:
            Union[Dict[str, torch.Tensor],torch.Tensor]: IoU for each class
        """
        IoU = self.get_iou_from_mat(self.mat.clone())
        if self.ignore_bg:
            mIoU = torch.nanmean(IoU[1:])  # .mean()
        else:
            mIoU = torch.nanmean(IoU)  # .mean()

        if self.per_class:
            IoU = {self.name + "_" + self.labels[i]: IoU[i] for i in range(len(IoU))}
            IoU["mean" + self.name] = mIoU
            return IoU
        else:
            return mIoU
