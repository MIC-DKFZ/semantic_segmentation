from typing import Any

import albumentations as A
import torch
from vidata.registry import register_task
from vidata.task_manager import MultiLabelSegmentationManager


@register_task("multilabel")
class MultiLabelSegmentationTorchManager(MultiLabelSegmentationManager):
    @staticmethod
    def reduce(pred: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(pred) >= 0.5

    @staticmethod
    def apply_transforms(target: dict[str, Any], transforms: A.transforms) -> tuple[Any, ...]:
        if transforms is not None:
            if "mask" in target:
                target["mask"] = target["mask"].transpose((1, 2, 0))
            transformed = transforms(**target)
            if "mask" in transformed:
                if isinstance(transformed["mask"], torch.Tensor):
                    transformed["mask"] = transformed["mask"].permute(2, 0, 1)
                else:
                    transformed["mask"] = transformed["mask"].transpose((2, 0, 1))
            return tuple(transformed[k] for k in target)
        return tuple(target[k] for k in target)
