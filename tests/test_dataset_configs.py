from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf
from vidata import ConfigManager

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
pytestmark = pytest.mark.integration


@dataclass(frozen=True)
class DatasetContract:
    config_file: str
    preprocessing_script: str
    train_len: int
    val_len: int
    classes: int
    height_range: tuple[int, int]
    width_range: tuple[int, int]


DATASET_SEMSEG_TABLE: dict[str, DatasetContract] = {
    "cityscapes": DatasetContract(
        config_file="cityscapes.yaml",
        preprocessing_script="process_cityscapes.py",
        train_len=2_975,
        val_len=500,
        classes=19,
        height_range=(1024, 1024),
        width_range=(2048, 2048),
    ),
    "pascal_context": DatasetContract(
        config_file="pascal_context.yaml",
        preprocessing_script="process_pascal_context.py",
        train_len=4_998,
        val_len=5_105,
        classes=59,
        height_range=(71, 500),
        width_range=(142, 500),
    ),
    "ade20k": DatasetContract(
        config_file="ade20k.yaml",
        preprocessing_script="process_ade20k.py",
        train_len=20_210,
        val_len=2_000,
        classes=150,
        height_range=(96, 2100),
        width_range=(130, 2100),
    ),
    "coco_stuff": DatasetContract(
        config_file="coco_stuff.yaml",
        preprocessing_script="preprocess_cocostuff.py",
        train_len=118_287,
        val_len=5_000,
        classes=171,
        height_range=(51, 640),
        width_range=(59, 640),
    ),
    "lip": DatasetContract(
        config_file="lip.yaml",
        preprocessing_script="preprocess_lip.py",
        train_len=30_462,
        val_len=10_000,
        classes=20,
        height_range=(36, 640),
        width_range=(21, 640),
    ),
}

DATASET_MULTILABEL_TABLE: dict[str, DatasetContract] = {
    "dacl10k": DatasetContract(
        config_file="dacl10k.yaml",
        preprocessing_script="process_dacl10k.py",
        train_len=6_935,
        val_len=975,
        classes=19,
        height_range=(512, 512),
        width_range=(512, 512),
    ),
}


def compose_dataset_with_environment(
    dataset_name: str, environment_name: str = "local"
) -> DictConfig:
    """
    Compose standalone dataset config with environment paths only.

    We intentionally do not resolve OmegaConf here because dataset internals use
    relative interpolation and are expected to be interpreted by downstream config consumers.
    """
    env_cfg = OmegaConf.load(CONFIG_DIR / "environment" / f"{environment_name}.yaml")
    dataset_cfg = OmegaConf.load(CONFIG_DIR / "dataset" / f"{dataset_name}.yaml")
    cfg = OmegaConf.merge(env_cfg, {"dataset": dataset_cfg})
    return cfg


@pytest.mark.parametrize("dataset_name", tuple(DATASET_SEMSEG_TABLE.keys()))
def test_semseg_dataset_configs(dataset_name: str) -> None:
    contract = DATASET_SEMSEG_TABLE[dataset_name]

    assert (CONFIG_DIR / "dataset" / contract.config_file).exists()
    assert (
        REPO_ROOT
        / "src"
        / "semantic_segmentation"
        / "datasets"
        / "preprocessing"
        / contract.preprocessing_script
    ).exists()

    cfg = compose_dataset_with_environment(dataset_name=dataset_name)
    dataset_cm = ConfigManager(cfg.dataset)

    image_layer = dataset_cm["Images"]
    label_layer = dataset_cm["Labels"]
    image_loader = image_layer.data_loader()
    label_loader = label_layer.data_loader()

    assert int(label_layer.classes) == contract.classes

    split_lengths: dict[str, int] = {}
    for split in ("train", "val", "test"):
        image_fm = image_layer.file_manager(split)
        label_fm = label_layer.file_manager(split)

        assert len(image_fm) == len(label_fm), f"{dataset_name}/{split}: image-label mismatch"
        assert len(image_fm) > 0, f"{dataset_name}/{split}: empty split"
        split_lengths[split] = len(image_fm)

        img_arr, _ = image_loader(image_fm[0])
        lbl_arr, _ = label_loader(label_fm[0])

        assert img_arr.size > 0, f"{dataset_name}/{split}: image load failed"
        assert lbl_arr.size > 0, f"{dataset_name}/{split}: label load failed"
        assert len(img_arr.shape) == 3, f"{dataset_name}/{split}: expected RGB image array"
        assert len(lbl_arr.shape) == 2, f"{dataset_name}/{split}: expected 2D label array"
        assert img_arr.shape[0] == lbl_arr.shape[0], f"{dataset_name}/{split}: height mismatch"
        assert img_arr.shape[1] == lbl_arr.shape[1], f"{dataset_name}/{split}: width mismatch"
        assert img_arr.shape[2] == 3, f"{dataset_name}/{split}: expected 3 RGB channels"

        assert (
            contract.height_range[0] <= img_arr.shape[0] <= contract.height_range[1]
        ), f"{dataset_name}/{split}: height out of range"
        assert (
            contract.width_range[0] <= img_arr.shape[1] <= contract.width_range[1]
        ), f"{dataset_name}/{split}: width out of range"

        assert (
            np.max(lbl_arr != label_layer.ignore_index) < contract.classes and np.min(lbl_arr) >= 0
        ), f"{dataset_name}/{split}: label out of range"

    assert split_lengths["train"] == contract.train_len
    assert split_lengths["val"] == contract.val_len
    assert split_lengths["test"] == contract.val_len


@pytest.mark.parametrize("dataset_name", tuple(DATASET_MULTILABEL_TABLE.keys()))
def test_multilabel_dataset_configs(dataset_name: str) -> None:
    contract = DATASET_MULTILABEL_TABLE[dataset_name]

    assert (CONFIG_DIR / "dataset" / contract.config_file).exists()
    assert (
        REPO_ROOT
        / "src"
        / "semantic_segmentation"
        / "datasets"
        / "preprocessing"
        / contract.preprocessing_script
    ).exists()

    cfg = compose_dataset_with_environment(dataset_name=dataset_name)
    dataset_cm = ConfigManager(cfg.dataset)

    image_layer = dataset_cm["Images"]
    label_layer = dataset_cm["Labels"]
    image_loader = image_layer.data_loader()
    label_loader = label_layer.data_loader()

    assert int(label_layer.classes) == contract.classes

    split_lengths: dict[str, int] = {}
    for split in ("train", "val", "test"):
        image_fm = image_layer.file_manager(split)
        label_fm = label_layer.file_manager(split)

        assert len(image_fm) == len(label_fm), f"{dataset_name}/{split}: image-label mismatch"
        assert len(image_fm) > 0, f"{dataset_name}/{split}: empty split"
        split_lengths[split] = len(image_fm)

        img_arr, _ = image_loader(image_fm[0])
        lbl_arr, _ = label_loader(label_fm[0])

        assert img_arr.size > 0, f"{dataset_name}/{split}: image load failed"
        assert lbl_arr.size > 0, f"{dataset_name}/{split}: label load failed"
        assert len(img_arr.shape) == 3, f"{dataset_name}/{split}: expected RGB image array"
        assert len(lbl_arr.shape) == 3, f"{dataset_name}/{split}: expected 3D label array"
        assert img_arr.shape[0] == lbl_arr.shape[1], f"{dataset_name}/{split}: height mismatch"
        assert img_arr.shape[1] == lbl_arr.shape[2], f"{dataset_name}/{split}: width mismatch"
        assert img_arr.shape[2] == 3, f"{dataset_name}/{split}: expected 3 RGB channels"
        assert lbl_arr.shape[0] == label_layer.classes, f"{dataset_name}/{split}: class mismatch"

        assert (
            contract.height_range[0] <= img_arr.shape[0] <= contract.height_range[1]
        ), f"{dataset_name}/{split}: height out of range"
        assert (
            contract.width_range[0] <= img_arr.shape[1] <= contract.width_range[1]
        ), f"{dataset_name}/{split}: width out of range"

        assert (
            np.max(lbl_arr != label_layer.ignore_index) <= 1 and np.min(lbl_arr) >= 0
        ), f"{dataset_name}/{split}: label out of range"

    assert split_lengths["train"] == contract.train_len
    assert split_lengths["val"] == contract.val_len
    assert split_lengths["test"] == contract.val_len
