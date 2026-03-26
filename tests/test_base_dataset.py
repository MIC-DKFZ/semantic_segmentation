from __future__ import annotations

import albumentations as A
import numpy as np
import pytest
import torch
from albumentations.pytorch import ToTensorV2

pytest.importorskip("vidata")

from semantic_segmentation.datasets.base_dataset import BaseDataset
from semantic_segmentation.task import (
    MultiLabelSegmentationTorchManager,
    SemanticSegmentationTorchManager,
)
from tests.test_utils import (
    DummyFileManager,
    DummyImageLoader,
    DummyMultilabelLoader,
    DummySemSegLoader,
)

H, W, CLASSES = 32, 64, 7
BASE_LEN = 4
NUM_SAMPLES = 7
TRANSFORM_HW = 43


def _build_transform():
    return A.Compose(
        [
            A.Resize(height=TRANSFORM_HW, width=TRANSFORM_HW),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ]
    )


def _assert_meta(meta: dict):
    assert isinstance(meta, dict)
    assert isinstance(meta["file_name"], str) and len(meta["file_name"]) > 0
    assert isinstance(meta["label_name"], str) and len(meta["label_name"]) > 0


def _build_semseg_datasets():
    image_fm, label_fm = DummyFileManager(BASE_LEN), DummyFileManager(BASE_LEN)
    image_loader = DummyImageLoader(h=H, w=W, c=3)
    label_loader = DummySemSegLoader(h=H, w=W, classes=CLASSES)
    task_manager = SemanticSegmentationTorchManager()
    transform = _build_transform()

    dataset = BaseDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=image_loader,
        label_loader=label_loader,
        task_manager=task_manager,
        transforms=None,
    )
    dataset_num = BaseDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=image_loader,
        label_loader=label_loader,
        task_manager=task_manager,
        transforms=None,
        num_samples=NUM_SAMPLES,
    )
    dataset_trans = BaseDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=image_loader,
        label_loader=label_loader,
        task_manager=task_manager,
        transforms=transform,
    )
    return dataset, dataset_num, dataset_trans


def _build_multilabel_datasets():
    image_fm, label_fm = DummyFileManager(BASE_LEN), DummyFileManager(BASE_LEN)
    image_loader = DummyImageLoader(h=H, w=W, c=3)
    label_loader = DummyMultilabelLoader(h=H, w=W, classes=CLASSES)
    task_manager = MultiLabelSegmentationTorchManager()
    transform = _build_transform()

    dataset = BaseDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=image_loader,
        label_loader=label_loader,
        task_manager=task_manager,
        transforms=None,
    )
    dataset_num = BaseDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=image_loader,
        label_loader=label_loader,
        task_manager=task_manager,
        transforms=None,
        num_samples=NUM_SAMPLES,
    )
    dataset_trans = BaseDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=image_loader,
        label_loader=label_loader,
        task_manager=task_manager,
        transforms=transform,
    )
    return dataset, dataset_num, dataset_trans


def test_base_dataset_semseg():
    dataset, dataset_num, dataset_trans = _build_semseg_datasets()

    assert len(dataset) == BASE_LEN
    assert len(dataset_num) == NUM_SAMPLES
    assert len(dataset_trans) == BASE_LEN

    for i in range(len(dataset)):
        image, label, meta = dataset[i]
        assert isinstance(image, np.ndarray)
        assert isinstance(label, np.ndarray)
        assert image.shape == (H, W, 3)
        assert label.shape == (H, W)
        assert np.max(label) < CLASSES
        assert np.min(label) >= 0
        _assert_meta(meta)

    for i in range(len(dataset_num)):
        image, label, meta = dataset_num[i]
        assert isinstance(image, np.ndarray)
        assert isinstance(label, np.ndarray)
        assert image.shape == (H, W, 3)
        assert label.shape == (H, W)
        assert np.max(label) < CLASSES
        assert np.min(label) >= 0
        _assert_meta(meta)

    for i in range(len(dataset_trans)):
        image, label, meta = dataset_trans[i]
        assert isinstance(image, torch.Tensor)
        assert isinstance(label, torch.Tensor)
        assert image.shape == (3, TRANSFORM_HW, TRANSFORM_HW)
        assert label.shape == (TRANSFORM_HW, TRANSFORM_HW)
        assert torch.max(label) < CLASSES
        assert torch.min(label) >= 0
        _assert_meta(meta)


def test_base_dataset_multilabel():
    dataset, dataset_num, dataset_trans = _build_multilabel_datasets()

    assert len(dataset) == BASE_LEN
    assert len(dataset_num) == NUM_SAMPLES
    assert len(dataset_trans) == BASE_LEN

    for i in range(len(dataset)):
        image, label, meta = dataset[i]
        assert isinstance(image, np.ndarray)
        assert isinstance(label, np.ndarray)
        assert image.shape == (H, W, 3)
        assert label.shape == (CLASSES, H, W)
        assert np.max(label) <= 1
        assert np.min(label) >= 0
        _assert_meta(meta)

    for i in range(len(dataset_num)):
        image, label, meta = dataset_num[i]
        assert isinstance(image, np.ndarray)
        assert isinstance(label, np.ndarray)
        assert image.shape == (H, W, 3)
        assert label.shape == (CLASSES, H, W)
        assert np.max(label) <= 1
        assert np.min(label) >= 0
        _assert_meta(meta)

    for i in range(len(dataset_trans)):
        image, label, meta = dataset_trans[i]
        assert isinstance(image, torch.Tensor)
        assert isinstance(label, torch.Tensor)
        assert image.shape == (3, TRANSFORM_HW, TRANSFORM_HW)
        assert label.shape == (CLASSES, TRANSFORM_HW, TRANSFORM_HW)
        assert torch.max(label) <= 1
        assert torch.min(label) >= 0
        _assert_meta(meta)
