import torch

from semantic_segmentation.metrics.multilabel_segmentation.confmat import ConfusionMatrix


class IoU(ConfusionMatrix):
    """IoU metric for multilabel segmentation."""

    def __init__(
        self,
        per_class: bool = False,
        name: str = "IoU",
        replace_nan: bool = True,
        **kwargs,
    ):
        kwargs.pop("ignore_bg", None)
        super().__init__(**kwargs)
        self.per_class = per_class
        self.name = name
        self.replace_nan = replace_nan

    def get_iou_from_mat(self, confmat: torch.Tensor) -> torch.Tensor:
        tp = confmat[:, 1, 1].float()
        fp = confmat[:, 0, 1].float()
        fn = confmat[:, 1, 0].float()
        iou = tp / (tp + fp + fn)
        if self.replace_nan:
            iou = torch.nan_to_num(iou, nan=0.0)
        return iou

    def compute(self) -> dict[str, torch.Tensor] | torch.Tensor:
        iou = self.get_iou_from_mat(self.mat.clone())
        miou = torch.nanmean(iou)

        if self.per_class:
            out = {self.name + "_" + self.labels[i]: iou[i] for i in range(len(iou))}
            out["mean" + self.name] = miou
            return out
        return miou
