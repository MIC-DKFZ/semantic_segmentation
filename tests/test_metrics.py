from __future__ import annotations

import pytest
import torch

from semantic_segmentation.metrics.multilabel_segmentation.confmat import (
    ConfusionMatrix as MLConfusionMatrix,
)
from semantic_segmentation.metrics.multilabel_segmentation.dice import Dice as MLDice
from semantic_segmentation.metrics.multilabel_segmentation.iou import IoU as MLIoU
from semantic_segmentation.metrics.semantic_segmentation.confmat import (
    ConfusionMatrix as SemSegConfusionMatrix,
)
from semantic_segmentation.metrics.semantic_segmentation.dice import Dice as SemSegDice
from semantic_segmentation.metrics.semantic_segmentation.iou import IoU as SemSegIoU


def _semseg_logits_from_labels(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    one_hot = torch.nn.functional.one_hot(labels, num_classes=num_classes).permute(0, 3, 1, 2)
    return one_hot.float() * 10.0


def test_semseg_confusion_matrix_update() -> None:
    metric = SemSegConfusionMatrix(num_classes=2)
    gt = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long)
    pred_labels = torch.tensor([[[0, 1], [0, 0]]], dtype=torch.long)
    pred_logits = _semseg_logits_from_labels(pred_labels, num_classes=2)

    metric.update(pred_logits, gt)
    expected = torch.tensor([[2, 0], [1, 1]], dtype=torch.int64)
    assert torch.equal(metric.mat.cpu(), expected)


def test_semseg_iou_and_dice_values() -> None:
    gt = torch.tensor([[[0, 1], [1, 0]]], dtype=torch.long)
    pred_labels = torch.tensor([[[0, 1], [0, 0]]], dtype=torch.long)
    pred_logits = _semseg_logits_from_labels(pred_labels, num_classes=2)

    iou = SemSegIoU(num_classes=2, per_class=False, ignore_bg=False)
    dice = SemSegDice(num_classes=2, per_class=False, ignore_bg=False)
    iou.update(pred_logits, gt)
    dice.update(pred_logits, gt)

    expected_miou = torch.tensor((2.0 / 3.0 + 1.0 / 2.0) / 2.0)
    expected_mdice = torch.tensor((4.0 / 5.0 + 2.0 / 3.0) / 2.0)
    assert torch.isclose(iou.compute(), expected_miou, atol=1e-6)
    assert torch.isclose(dice.compute(), expected_mdice, atol=1e-6)

    iou_pc = SemSegIoU(num_classes=2, labels=["bg", "fg"], per_class=True, ignore_bg=True)
    iou_pc.update(pred_logits, gt)
    out = iou_pc.compute()
    assert "IoU_bg" in out
    assert "IoU_fg" in out
    assert "meanIoU" in out
    assert torch.isclose(out["meanIoU"], torch.tensor(0.5), atol=1e-6)


def test_semseg_confusion_matrix_respects_ignore_index() -> None:
    metric = SemSegConfusionMatrix(num_classes=2, ignore_index=-1)
    gt = torch.tensor([[[0, -1], [1, 1]]], dtype=torch.long)
    pred_labels = torch.tensor([[[0, 1], [0, 1]]], dtype=torch.long)
    pred_logits = _semseg_logits_from_labels(pred_labels, num_classes=2)

    metric.update(pred_logits, gt)
    expected = torch.tensor([[1, 0], [1, 1]], dtype=torch.int64)
    assert torch.equal(metric.mat.cpu(), expected)


def test_semseg_iou_and_dice_respect_ignore_index() -> None:
    gt = torch.tensor([[[0, -1], [1, 1]]], dtype=torch.long)
    pred_labels = torch.tensor([[[0, 1], [0, 1]]], dtype=torch.long)
    pred_logits = _semseg_logits_from_labels(pred_labels, num_classes=2)

    iou = SemSegIoU(num_classes=2, per_class=False, ignore_bg=False, ignore_index=-1)
    dice = SemSegDice(num_classes=2, per_class=False, ignore_bg=False, ignore_index=-1)
    iou.update(pred_logits, gt)
    dice.update(pred_logits, gt)

    assert torch.isclose(iou.compute(), torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(dice.compute(), torch.tensor(2.0 / 3.0), atol=1e-6)


def test_multilabel_confusion_matrix_update() -> None:
    metric = MLConfusionMatrix(num_classes=2, threshold=0.5)
    gt = torch.tensor(
        [
            [
                [[1, 0], [1, 0]],
                [[0, 1], [0, 1]],
            ]
        ],
        dtype=torch.float32,
    )
    pred = torch.tensor(
        [
            [
                [[1, 1], [0, 0]],
                [[0, 1], [0, 0]],
            ]
        ],
        dtype=torch.float32,
    )

    metric.update(pred, gt)
    expected = torch.tensor(
        [
            [[1, 1], [1, 1]],
            [[2, 0], [1, 1]],
        ],
        dtype=torch.int64,
    )
    assert torch.equal(metric.compute().cpu(), expected)


def test_multilabel_confusion_matrix_respects_ignore_index() -> None:
    metric = MLConfusionMatrix(num_classes=1, threshold=0.5, ignore_index=-1)
    gt = torch.tensor([[[[1, -1], [0, 1]]]], dtype=torch.float32)
    pred = torch.tensor([[[[1, 1], [0, 0]]]], dtype=torch.float32)

    metric.update(pred, gt)
    expected = torch.tensor([[[1, 0], [1, 1]]], dtype=torch.int64)
    assert torch.equal(metric.compute().cpu(), expected)


def test_multilabel_iou_and_dice_values() -> None:
    gt = torch.tensor(
        [
            [
                [[1, 0], [1, 0]],
                [[0, 1], [0, 1]],
            ]
        ],
        dtype=torch.float32,
    )
    pred_logits = torch.tensor(
        [
            [
                [[10, 10], [-10, -10]],
                [[-10, 10], [-10, -10]],
            ]
        ],
        dtype=torch.float32,
    )

    iou = MLIoU(num_classes=2, per_class=False)
    dice = MLDice(num_classes=2, per_class=False)
    iou.update(pred_logits, gt)
    dice.update(pred_logits, gt)

    expected_miou = torch.tensor((1.0 / 3.0 + 1.0 / 2.0) / 2.0)
    expected_mdice = torch.tensor((1.0 / 2.0 + 2.0 / 3.0) / 2.0)
    assert torch.isclose(iou.compute(), expected_miou, atol=1e-6)
    assert torch.isclose(dice.compute(), expected_mdice, atol=1e-6)

    dice_pc = MLDice(num_classes=2, labels=["bg", "fg"], per_class=True)
    dice_pc.update(pred_logits, gt)
    out = dice_pc.compute()
    assert "Dice_bg" in out
    assert "Dice_fg" in out
    assert "meanDice" in out
    assert torch.isclose(out["meanDice"], torch.tensor((1.0 / 2.0 + 2.0 / 3.0) / 2.0), atol=1e-6)


def test_multilabel_iou_and_dice_respect_ignore_index() -> None:
    gt = torch.tensor([[[[1, -1], [0, 1]]]], dtype=torch.float32)
    pred_logits = torch.tensor([[[[10, 10], [-10, -10]]]], dtype=torch.float32)

    iou = MLIoU(num_classes=1, per_class=False, ignore_index=-1)
    dice = MLDice(num_classes=1, per_class=False, ignore_index=-1)
    iou.update(pred_logits, gt)
    dice.update(pred_logits, gt)

    assert torch.isclose(iou.compute(), torch.tensor(0.5), atol=1e-6)
    assert torch.isclose(dice.compute(), torch.tensor(2.0 / 3.0), atol=1e-6)


def test_multilabel_confmat_validates_shape() -> None:
    metric = MLConfusionMatrix(num_classes=2)
    pred = torch.zeros((1, 2, 2, 2), dtype=torch.float32)
    gt = torch.zeros((1, 2, 2), dtype=torch.float32)  # missing channel dim

    with pytest.raises(ValueError, match="Expected pred/gt with shape"):
        metric.update(pred, gt)
