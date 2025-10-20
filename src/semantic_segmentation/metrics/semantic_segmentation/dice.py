from typing import Dict, Union

import torch

from semantic_segmentation.metrics.semantic_segmentation.confmat import ConfusionMatrix


class Dice(ConfusionMatrix):
    """Dice metric for semantic segmentation."""

    def __init__(
        self,
        per_class: bool = False,
        name: str = "Dice",
        replace_nan: bool = True,
        ignore_bg: bool = False,
        **kwargs,
    ):
        """Init the Dice Class as subclass of ConfusionMatrix.

        Args:
            per_class (bool): If False the mean Dice over the classes is returned. If True additionally the Dice for each class is returned
            name (str): Name of the metric, used as prefix for logging the class scores
            replace_nan (bool): replace NaN by 0.0
            **kwargs: arguments passed to the super class (ConfusionMatrix)
        """

        super().__init__(**kwargs)

        self.per_class = per_class
        self.name = name
        self.replace_nan = replace_nan
        self.ignore_bg = ignore_bg

    def get_dice_from_mat(self, confmat: torch.Tensor) -> torch.Tensor:
        """Computing the Dice from a confusion matrix (class wise)

        Args:
            confmat (torch.Tensor):

        Returns:
            torch.Tensor: Dice
        """
        intersection = confmat.diag()
        Dice = 2 * intersection / (confmat.sum(1) + confmat.sum(0))

        # for using a ignore class
        # if self.ignore_class is not None and 0 <= self.ignore_class < self.num_classes:
        #    Dice = torch.cat((Dice[: self.ignore_class], Dice[self.ignore_class + 1 :]))

        return Dice

    def compute(self) -> Union[Dict[str, torch.Tensor], torch.Tensor]:
        """Compute the Dice from the confusion matrix. Depended on initialization return mean Dice
        and Dice per class or only mean Dice.

        Returns:
            Union[Dict[str, torch.Tensor],torch.Tensor]: Dice for each class
        """
        Dice = self.get_dice_from_mat(self.mat.clone())

        # if self.replace_nan:
        #     Dice[Dice.isnan()] = 0.0

        if self.ignore_bg:
            mDice = torch.nanmean(Dice[1:])  # .mean()
        else:
            mDice = torch.nanmean(Dice)  # mean()

        if self.per_class:
            if self.ignore_bg:
                Dice = {self.name + "_" + self.labels[i]: Dice[i] for i in range(1, len(Dice))}
            else:
                Dice = {self.name + "_" + self.labels[i]: Dice[i] for i in range(len(Dice))}
            Dice["mean" + self.name] = mDice
            return Dice
        else:
            return mDice
