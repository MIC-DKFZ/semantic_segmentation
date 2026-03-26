from __future__ import annotations

from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

pytest.importorskip("albumentations")

from semantic_segmentation.task import (  # noqa: E402
    MultiLabelSegmentationTorchManager,
    SemanticSegmentationTorchManager,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
AUG_ROOT = REPO_ROOT / "config" / "augmentation"
DEFAULT_AUG_CFG = OmegaConf.load(AUG_ROOT / "cfg" / "default.yaml")

NUM_CLASSES = 4
INPUT_HEIGHT = 41
INPUT_WIDTH = 63
TARGET_SIZE = (32, 48)


def _all_augmentation_files() -> list[Path]:
    files: list[Path] = []
    for split in ("train", "val", "test"):
        files.extend(sorted((AUG_ROOT / split).glob("*.yaml")))
    return files


def _policy_cases_for_file(cfg_path: Path) -> list[str | None]:
    if cfg_path.parent.name in {"train", "val"}:
        return ["crop_pad", "resize", "resize_short_crop", None]
    return [None]


def _build_pipeline_cfg(cfg_path: Path, policy: str | None) -> DictConfig:
    aug_cfg = OmegaConf.load(cfg_path)
    base = OmegaConf.create({"augmentation": {"cfg": DEFAULT_AUG_CFG, "pipeline": aug_cfg}})
    overrides = OmegaConf.create(
        {
            "augmentation": {
                "cfg": {
                    "target_size": list(TARGET_SIZE),
                    "policy": policy,
                    "scale": [0.8, 1.2],
                    "mean": [0.485, 0.456, 0.406],
                    "std": [0.229, 0.224, 0.225],
                    "vflip": True,
                    "hflip": True,
                    "spatial_intensity": 0.4,
                    "translate": True,
                    "color_intensity": 0.4,
                    "num_ops": 3,
                }
            }
        }
    )
    cfg = OmegaConf.merge(base, overrides)
    OmegaConf.to_container(cfg, resolve=True)
    return cfg.augmentation.pipeline


def _dummy_image() -> np.ndarray:
    return np.random.randint(0, 256, (INPUT_HEIGHT, INPUT_WIDTH, 3), dtype=np.uint8)


def _dummy_semseg_mask() -> np.ndarray:
    return np.random.randint(0, NUM_CLASSES, (INPUT_HEIGHT, INPUT_WIDTH), dtype=np.uint8)


def _dummy_multilabel_mask() -> np.ndarray:
    return np.random.randint(0, 2, (NUM_CLASSES, INPUT_HEIGHT, INPUT_WIDTH), dtype=np.uint8)


def _expected_hw(split: str, policy: str | None) -> tuple[int, int]:
    if split in {"train", "val"} and policy is not None:
        return TARGET_SIZE
    return (INPUT_HEIGHT, INPUT_WIDTH)


def _case_id(case: tuple[Path, str | None, str]) -> str:
    cfg_path, policy, task = case
    policy_id = "none" if policy is None else policy
    return f"{cfg_path.parent.name}/{cfg_path.stem}-{task}-policy={policy_id}"


CASES: list[tuple[Path, str | None, str]] = []
for _cfg_path in _all_augmentation_files():
    for _policy in _policy_cases_for_file(_cfg_path):
        for _task in ("semseg", "multilabel"):
            CASES.append((_cfg_path, _policy, _task))
CASE_IDS = [_case_id(case) for case in CASES]


@pytest.mark.parametrize(("cfg_path", "policy", "task"), CASES, ids=CASE_IDS)
def test_augmentation_configs_run_for_semseg_and_multilabel(
    cfg_path: Path, policy: str | None, task: str
) -> None:
    pipeline_cfg = _build_pipeline_cfg(cfg_path, policy)
    transforms = hydra.utils.instantiate(pipeline_cfg)
    split = cfg_path.parent.name
    exp_h, exp_w = _expected_hw(split, policy)

    image = _dummy_image()

    if task == "semseg":
        mask = _dummy_semseg_mask()
        image_t, mask_t = SemanticSegmentationTorchManager.apply_transforms(
            {"image": image, "mask": mask}, transforms
        )
        assert isinstance(image_t, torch.Tensor)
        assert isinstance(mask_t, torch.Tensor)
        assert image_t.shape == (3, exp_h, exp_w)
        assert mask_t.shape == (exp_h, exp_w)
        assert torch.max(mask_t) < NUM_CLASSES
        assert torch.min(mask_t) >= 0
    else:
        mask = _dummy_multilabel_mask()
        image_t, mask_t = MultiLabelSegmentationTorchManager.apply_transforms(
            {"image": image, "mask": mask}, transforms
        )
        assert isinstance(image_t, torch.Tensor)
        assert isinstance(mask_t, torch.Tensor)
        assert image_t.shape == (3, exp_h, exp_w)
        assert mask_t.shape == (NUM_CLASSES, exp_h, exp_w)
        assert torch.max(mask_t) <= 1
        assert torch.min(mask_t) >= 0
