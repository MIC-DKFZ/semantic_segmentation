from __future__ import annotations

from pathlib import Path

import hydra
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from semantic_segmentation.modules.targetmodule import first_from_dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "config"
MODEL_CONFIG_ROOT = CONFIG_ROOT / "model"
MODEL_CFGS = sorted(MODEL_CONFIG_ROOT.glob("*.yaml"))

NUM_CLASSES = 5

BASE_CONTEXT = OmegaConf.create(
    {
        "num_classes": NUM_CLASSES,
        "root_weights": str(PROJECT_ROOT / "pretrained_weights"),
    }
)

DEVICES = [
    pytest.param(torch.device("cpu"), id="cpu"),
    pytest.param(
        torch.device("cuda"),
        id="cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(),
            reason="CUDA not available",
        ),
    ),
]


def _load_cfg(path: Path) -> DictConfig:
    return OmegaConf.load(path)


def _build_model_root(model_cfg: DictConfig) -> DictConfig:
    # Mirror training shape: cfg.model points to the selected model group.
    return OmegaConf.merge(BASE_CONTEXT, OmegaConf.create({"model": model_cfg}))


def _make_runtime_safe(init_cfg: DictConfig) -> DictConfig:
    # Disable external weight loading to keep tests deterministic and offline.
    cfg = OmegaConf.create(OmegaConf.to_container(init_cfg, resolve=True))
    target = OmegaConf.select(cfg, "_target_", default="")

    if target.startswith("torchvision.models.segmentation."):
        if "weights" in cfg:
            cfg.weights = None
        if "weights_backbone" in cfg:
            cfg.weights_backbone = None

    if target in {
        "semantic_segmentation.models.hrnet.get_seg_model",
        "semantic_segmentation.models.hrnet_ocr.get_seg_model",
    }:
        if "pretrained" not in cfg:
            cfg.pretrained = False
        else:
            cfg.pretrained = False
        if "weights" not in cfg:
            cfg.weights = None
        else:
            cfg.weights = None

    return cfg


@pytest.mark.parametrize("cfg_path", MODEL_CFGS, ids=lambda p: p.stem)
def test_model_config(cfg_path: Path) -> None:
    cfg = _build_model_root(_load_cfg(cfg_path))
    model_cfg = cfg.model
    assert "name" in model_cfg, f"{model_cfg}: name node is missing."
    assert "init" in model_cfg, f"{model_cfg.name}: init node is missing."
    assert "_target_" in model_cfg.init, f"{model_cfg.name}: init node is missing _target_."
    _ = OmegaConf.to_container(model_cfg, resolve=True)
    model_cfg.pretrained = None  # Disable pretrained weights
    _ = OmegaConf.to_container(model_cfg, resolve=True)


@pytest.mark.parametrize("cfg_path", MODEL_CFGS, ids=lambda p: p.stem)
def test_model_init(cfg_path: Path):
    cfg = _build_model_root(_load_cfg(cfg_path))
    model_cfg = cfg.model
    options = list(model_cfg.weights.keys()) + [None]
    for pretrained in options:
        model_cfg.pretrained = pretrained
        model = hydra.utils.instantiate(model_cfg.init)
        assert isinstance(model, torch.nn.Module)


@pytest.mark.parametrize("cfg_path", MODEL_CFGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("device", DEVICES)
def test_model_forward(cfg_path: Path, device: torch.device):
    cfg = _build_model_root(_load_cfg(cfg_path))
    model_cfg = cfg.model
    model_cfg.pretrained = None
    model = hydra.utils.instantiate(model_cfg.init)
    model = model.to(device=device)
    model.eval()
    x = torch.randn(1, 3, 64, 128, device=device)
    with torch.inference_mode():
        y = model(x)
    out = first_from_dict(y) if isinstance(y, dict) else y
    assert out.device.type == device.type, f"{model_cfg.name}: forward output must be on {device}."
    assert isinstance(
        out, torch.Tensor
    ), f"{model_cfg.name}: forward output must be Tensor or dict containing a Tensor."

    assert (
        out.shape[0] == x.shape[0]
    ), f"{model_cfg.name}: expect [1,NUM_CLASSES,64,64] but got {out.shape}"
    assert (
        out.shape[1] == NUM_CLASSES
    ), f"{model_cfg.name}: expect [1,NUM_CLASSES,64,64] but got {out.shape}"
    assert (
        out.shape[2] == x.shape[2]
    ), f"{model_cfg.name}: expect [1,NUM_CLASSES,64,64] but got {out.shape}"
    assert (
        out.shape[3] == x.shape[3]
    ), f"{model_cfg.name}: expect [1,NUM_CLASSES,64,64] but got {out.shape}"

    model.train()
    x = torch.randn(2, 3, 64, 128, device=device)
    y = model(x)
    out = first_from_dict(y) if isinstance(y, dict) else y
    print(out.shape, "Shape")
    assert out.device.type == device.type, f"{model_cfg.name}: forward output must be on {device}."
    assert isinstance(
        out, torch.Tensor
    ), f"{model_cfg.name}: forward output must be Tensor or dict containing a Tensor."

    assert (
        out.shape[0] == x.shape[0]
    ), f"{model_cfg.name}: expect [1,NUM_CLASSES,64,64] but got {out.shape}"
    assert (
        out.shape[1] == NUM_CLASSES
    ), f"{model_cfg.name}: expect [1,NUM_CLASSES,64,64] but got {out.shape}"
    assert (
        out.shape[2] == x.shape[2]
    ), f"{model_cfg.name}: expect [1,NUM_CLASSES,64,64] but got {out.shape}"
    assert (
        out.shape[3] == x.shape[3]
    ), f"{model_cfg.name}: expect [1,NUM_CLASSES,64,64] but got {out.shape}"

    loss = out.mean()
    loss.backward()
    has_grad = any(p.grad is not None for p in model.parameters())
    assert has_grad
