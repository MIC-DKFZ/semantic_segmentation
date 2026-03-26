import torch

from semantic_segmentation.metrics.multilabel_segmentation.confmat import ConfusionMatrix


class Dice(ConfusionMatrix):
    """Dice metric for multilabel segmentation."""

    def __init__(
        self,
        per_class: bool = False,
        name: str = "Dice",
        replace_nan: bool = True,
        **kwargs,
    ):
        kwargs.pop("ignore_bg", None)
        super().__init__(**kwargs)
        self.per_class = per_class
        self.name = name
        self.replace_nan = replace_nan

    def get_dice_from_mat(self, confmat: torch.Tensor) -> torch.Tensor:
        tp = confmat[:, 1, 1].float()
        fp = confmat[:, 0, 1].float()
        fn = confmat[:, 1, 0].float()
        dice = (2 * tp) / (2 * tp + fp + fn)
        if self.replace_nan:
            dice = torch.nan_to_num(dice, nan=0.0)
        return dice

    def compute(self) -> dict[str, torch.Tensor] | torch.Tensor:
        dice = self.get_dice_from_mat(self.mat.clone())
        mdice = torch.nanmean(dice)

        if self.per_class:
            out = {self.name + "_" + self.labels[i]: dice[i] for i in range(len(dice))}
            out["mean" + self.name] = mdice
            return out
        return mdice
