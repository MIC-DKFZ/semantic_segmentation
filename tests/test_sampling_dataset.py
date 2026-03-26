from __future__ import annotations

import json
import warnings
from pathlib import Path

import albumentations as A
import numpy as np
import pytest

pytest.importorskip("vidata")
from vidata.io import load_jsongz

from semantic_segmentation.datasets.sampling_dataset import SamplingDataset
from semantic_segmentation.task import (
    MultiLabelSegmentationTorchManager,
    SemanticSegmentationTorchManager,
)
from tests.test_utils import DummyFileManager, DummyImageLoader


class DeterministicSemSegLoader:
    def __init__(self, h: int = 32, w: int = 64, class_id: int = 1):
        self.h = h
        self.w = w
        self.class_id = class_id

    def __call__(self, path: str):
        label = np.full((self.h, self.w), self.class_id, dtype=np.uint8)
        return label, {"path": path}


class DeterministicMultilabelLoader:
    def __init__(self, h: int = 32, w: int = 64, classes: int = 5, class_id: int = 1):
        self.h = h
        self.w = w
        self.classes = classes
        self.class_id = class_id

    def __call__(self, path: str):
        label = np.zeros((self.classes, self.h, self.w), dtype=np.uint8)
        label[self.class_id, :, :] = 1
        return label, {"path": path}


class DropKeypointTaskManager:
    def apply_transforms(self, target: dict, transforms):
        transformed = transforms(**target)
        return transformed["image"], transformed["mask"], []


def _sequential_multiprocess_iter(func, iterables, **kwargs):
    for args in zip(*iterables, strict=False):
        func(*args)


def _write_sampling_map(sampling_dir: Path, class_id: int, label_stem: str) -> None:
    sampling_dir.mkdir(parents=True, exist_ok=True)
    with (sampling_dir / "sampling_class_map.json").open("w", encoding="utf-8") as f:
        json.dump({str(class_id): [label_stem]}, f)


def _write_coords_file(
    sampling_dir: Path,
    label_stem: str,
    class_id: int,
    h: int,
    w: int,
    label_name_with_ext: str,
    image_name_with_ext: str,
) -> None:
    coords_dir = sampling_dir / "coords"
    coords_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "shape": [h, w],
        "label_file": label_name_with_ext,
        "image_file": image_name_with_ext,
    }
    np.savez(
        coords_dir / f"{label_stem}.npz",
        meta=json.dumps(meta),
        **{f"class_{class_id}": np.array([0], dtype=np.uint32)},
    )


def test_sampling_dataset_random_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(SamplingDataset, "setup_sampling", lambda self: None)

    h, w, class_id = 32, 64, 1
    image_fm, label_fm = DummyFileManager(4), DummyFileManager(4)

    first_label = label_fm[0]
    label_stem = label_fm.name_from_path(first_label, False)
    _write_sampling_map(tmp_path, class_id=class_id, label_stem=label_stem)

    dataset = SamplingDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=DummyImageLoader(h=h, w=w, c=3),
        label_loader=DeterministicSemSegLoader(h=h, w=w, class_id=class_id),
        task_manager=SemanticSegmentationTorchManager(),
        sampling_dir=tmp_path,
        transforms=A.NoOp(),
        num_samples=7,
        random_sampling=1.0,
    )

    assert len(dataset) == 7
    image, label, meta = dataset[0]
    assert image.shape == (h, w, 3)
    assert label.shape == (h, w)
    assert np.max(label) == class_id
    assert np.min(label) == class_id
    assert isinstance(meta["file_name"], str) and len(meta["file_name"]) > 0
    assert isinstance(meta["label_name"], str) and len(meta["label_name"]) > 0


def test_sampling_dataset_class_based_branch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(SamplingDataset, "setup_sampling", lambda self: None)

    h, w, class_id = 32, 64, 1
    image_fm, label_fm = DummyFileManager(4), DummyFileManager(4)
    image_loader = DummyImageLoader(h=h, w=w, c=3)
    label_loader = DeterministicSemSegLoader(h=h, w=w, class_id=class_id)

    first_label_path = label_fm[0]
    first_image_path = image_fm[0]
    label_stem = label_fm.name_from_path(first_label_path, False)
    label_name = label_fm.name_from_path(first_label_path, True)
    image_name = image_fm.name_from_path(first_image_path, True)

    _write_sampling_map(tmp_path, class_id=class_id, label_stem=label_stem)
    _write_coords_file(
        tmp_path,
        label_stem=label_stem,
        class_id=class_id,
        h=h,
        w=w,
        label_name_with_ext=label_name,
        image_name_with_ext=image_name,
    )

    dataset = SamplingDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=image_loader,
        label_loader=label_loader,
        task_manager=SemanticSegmentationTorchManager(),
        sampling_dir=tmp_path,
        transforms=A.NoOp(),
        random_sampling=0.0,
    )

    image, label, meta = dataset[0]
    assert image.shape == (h, w, 3)
    assert label.shape == (h, w)
    assert label[0, 0] == class_id
    assert isinstance(meta["file_name"], str) and len(meta["file_name"]) > 0
    assert isinstance(meta["label_name"], str) and len(meta["label_name"]) > 0


def test_sampling_dataset_raises_when_sampling_map_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(SamplingDataset, "setup_sampling", lambda self: None)

    with pytest.raises(FileNotFoundError):
        SamplingDataset(
            image_file_manager=DummyFileManager(2),
            label_file_manager=DummyFileManager(2),
            image_loader=DummyImageLoader(h=32, w=64, c=3),
            label_loader=DeterministicSemSegLoader(h=32, w=64, class_id=1),
            task_manager=SemanticSegmentationTorchManager(),
            sampling_dir=tmp_path,
            transforms=A.NoOp(),
        )


def test_sampling_dataset_filters_sampling_map_to_known_label_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(SamplingDataset, "setup_sampling", lambda self: None)

    h, w, class_id = 32, 64, 1
    image_fm, label_fm = DummyFileManager(4), DummyFileManager(4)
    first_label = label_fm[0]
    label_stem = label_fm.name_from_path(first_label, False)

    with (tmp_path / "sampling_class_map.json").open("w", encoding="utf-8") as f:
        json.dump({"1": [label_stem, "missing_case"], "2": ["missing_only"]}, f)

    dataset = SamplingDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=DummyImageLoader(h=h, w=w, c=3),
        label_loader=DeterministicSemSegLoader(h=h, w=w, class_id=class_id),
        task_manager=SemanticSegmentationTorchManager(),
        sampling_dir=tmp_path,
        transforms=A.NoOp(),
        random_sampling=1.0,
    )

    assert "1" in dataset.sampling_map
    assert set(dataset.sampling_map["1"]) == {label_stem}
    assert "2" not in dataset.sampling_map


def test_sampling_dataset_creates_sampling_map_and_coords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "semantic_segmentation.datasets.sampling.sampler.multiprocess_iter",
        _sequential_multiprocess_iter,
    )

    h, w, class_id = 24, 40, 1
    image_fm, label_fm = DummyFileManager(3), DummyFileManager(3)

    dataset = SamplingDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=DummyImageLoader(h=h, w=w, c=3),
        label_loader=DeterministicSemSegLoader(h=h, w=w, class_id=class_id),
        task_manager=SemanticSegmentationTorchManager(),
        sampling_dir=tmp_path,
        transforms=A.NoOp(),
        random_sampling=0.0,
        num_sampling_points=25,
    )

    coords_files = list((tmp_path / "coords").glob("*.npz"))
    assert len(coords_files) > 0
    assert (tmp_path / "sampling_class_map.json.gz").exists()

    sampling_map = load_jsongz(tmp_path / "sampling_class_map.json.gz")
    assert len(sampling_map) > 0
    assert class_id in sampling_map or str(class_id) in sampling_map

    image, label, meta = dataset[0]
    assert image.shape == (h, w, 3)
    assert label.shape == (h, w)
    assert np.max(label) == class_id
    assert np.min(label) == class_id
    assert isinstance(meta["file_name"], str) and len(meta["file_name"]) > 0
    assert isinstance(meta["label_name"], str) and len(meta["label_name"]) > 0


def test_sampling_dataset_warns_once_when_keypoint_disappears(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(SamplingDataset, "setup_sampling", lambda self: None)

    h, w, class_id = 32, 64, 1
    image_fm, label_fm = DummyFileManager(3), DummyFileManager(3)

    first_label_path = label_fm[0]
    first_image_path = image_fm[0]
    label_stem = label_fm.name_from_path(first_label_path, False)
    label_name = label_fm.name_from_path(first_label_path, True)
    image_name = image_fm.name_from_path(first_image_path, True)

    _write_sampling_map(tmp_path, class_id=class_id, label_stem=label_stem)
    _write_coords_file(
        tmp_path,
        label_stem=label_stem,
        class_id=class_id,
        h=h,
        w=w,
        label_name_with_ext=label_name,
        image_name_with_ext=image_name,
    )

    dataset = SamplingDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=DummyImageLoader(h=h, w=w, c=3),
        label_loader=DeterministicSemSegLoader(h=h, w=w, class_id=class_id),
        task_manager=DropKeypointTaskManager(),
        sampling_dir=tmp_path,
        transforms=A.NoOp(),
        random_sampling=0.0,
    )

    with pytest.warns(UserWarning, match="Sampling Point disappeared"):
        _ = dataset[0]

    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        _ = dataset[0]
    assert not any("Sampling Point disappeared" in str(w.message) for w in warned)


def test_multilabel_sampling_dataset_creates_sampling_map_and_coords(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "semantic_segmentation.datasets.sampling.sampler.multiprocess_iter",
        _sequential_multiprocess_iter,
    )

    h, w, classes, class_id = 24, 40, 5, 1
    image_fm, label_fm = DummyFileManager(3), DummyFileManager(3)

    dataset = SamplingDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=DummyImageLoader(h=h, w=w, c=3),
        label_loader=DeterministicMultilabelLoader(h=h, w=w, classes=classes, class_id=class_id),
        task_manager=MultiLabelSegmentationTorchManager(),
        sampling_dir=tmp_path,
        transforms=A.NoOp(),
        random_sampling=1.0,
        num_sampling_points=25,
    )

    coords_files = list((tmp_path / "coords").glob("*.npz"))
    assert len(coords_files) > 0
    assert (tmp_path / "sampling_class_map.json.gz").exists()

    sampling_map = load_jsongz(tmp_path / "sampling_class_map.json.gz")
    assert len(sampling_map) > 0
    assert class_id in sampling_map or str(class_id) in sampling_map

    image, label, meta = dataset[0]
    assert image.shape == (h, w, 3)
    assert label.ndim == 3
    assert classes in label.shape
    assert np.max(label) <= 1
    assert np.min(label) >= 0
    assert isinstance(meta["file_name"], str) and len(meta["file_name"]) > 0
    assert isinstance(meta["label_name"], str) and len(meta["label_name"]) > 0


@pytest.mark.xfail(reason="Current class-based sampling path assumes 2D labels.", strict=False)
def test_multilabel_sampling_dataset_class_based_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        "semantic_segmentation.datasets.sampling.sampler.multiprocess_iter",
        _sequential_multiprocess_iter,
    )

    h, w, classes, class_id = 24, 40, 5, 1
    image_fm, label_fm = DummyFileManager(3), DummyFileManager(3)

    dataset = SamplingDataset(
        image_file_manager=image_fm,
        label_file_manager=label_fm,
        image_loader=DummyImageLoader(h=h, w=w, c=3),
        label_loader=DeterministicMultilabelLoader(h=h, w=w, classes=classes, class_id=class_id),
        task_manager=MultiLabelSegmentationTorchManager(),
        sampling_dir=tmp_path,
        transforms=A.NoOp(),
        random_sampling=0.0,
        num_sampling_points=25,
    )

    _ = dataset[0]
