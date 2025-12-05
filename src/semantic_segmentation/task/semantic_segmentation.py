from typing import Any

import albumentations as A
import torch
from vidata.registry import register_task
from vidata.task_manager import SemanticSegmentationManager


@register_task("semseg")
class SemanticSegmentationTorchManager(SemanticSegmentationManager):
    @staticmethod
    def reduce(pred: torch.Tensor) -> torch.Tensor:
        if len(pred.shape) == 3:
            return torch.argmax(pred, dim=0).to(dtype=torch.uint8)
        elif len(pred.shape) == 4:
            return torch.argmax(pred, dim=1).to(dtype=torch.uint8)
        else:
            raise ValueError(f"Unexpected input shape for reduction: {pred.shape}")

    @staticmethod
    def apply_transforms(target: dict[str, Any], transforms: A.transforms) -> tuple[Any, ...]:
        if transforms is not None:
            transformed = transforms(**target)
            return tuple(transformed[k] for k in target)
        else:
            transformed = target
        return transformed  # tuple(transformed[key] for key in target.keys())
