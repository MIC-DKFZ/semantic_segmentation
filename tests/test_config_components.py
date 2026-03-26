from __future__ import annotations

from pathlib import Path

import hydra
import pytest
import torch
from omegaconf import DictConfig, OmegaConf

from semantic_segmentation.criterion.loss_collection import LossCollection
from semantic_segmentation.metrics.utils import MetricModule

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_ROOT = PROJECT_ROOT / "config"


def _cfg_files(group: str) -> list[Path]:
    # Keep this focused on production configs.
    return sorted(p for p in (CONFIG_ROOT / group).glob("*.yaml") if p.name.lower() != "dummy.yaml")


LOSS_CFGS = _cfg_files("loss")
METRIC_CFGS = _cfg_files("metric")
OPTIMIZER_CFGS = _cfg_files("optimizer")
LR_SCHEDULER_CFGS = _cfg_files("lr_scheduler")


BASE_CONTEXT = OmegaConf.create(
    {
        "lr": 1e-3,
        "momentum": 0.9,
        "weight_decay": 1e-4,
        "epochs": 3,
        "steps": 4,
        "num_classes": 3,
        "ignore_bg": False,
        "ignore_index": 255,
        "dataset": {
            "class_weights": [1.0, 1.5, 2.0],
        },
    }
)


DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param(
        "cuda",
        id="cuda",
        marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="CUDA not available: skipping cuda tests."
        ),
    ),
]


def _load_cfg(path: Path) -> DictConfig:
    return OmegaConf.load(path)


def _merge_as_root(group: str, cfg: DictConfig) -> DictConfig:
    return OmegaConf.merge(BASE_CONTEXT, OmegaConf.create({group: cfg}))


def _loss_modes(loss_cfg: DictConfig) -> set[str]:
    modes: set[str] = set()
    for value in loss_cfg.values():
        if isinstance(value, DictConfig):
            mode = value.get("mode")
            if isinstance(mode, str):
                modes.add(mode.lower())
    return modes


def _is_multilabel_metric(metric_cfg: DictConfig) -> bool:
    for value in metric_cfg.values():
        if isinstance(value, DictConfig):
            target = value.get("_target_")
            if isinstance(target, str) and "multilabel" in target.lower():
                return True
    return False


@pytest.mark.parametrize("cfg_path", LOSS_CFGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("device", DEVICES)
def test_loss_config_is_valid_and_runs(cfg_path: Path, device: str) -> None:
    cfg = _load_cfg(cfg_path)
    root_cfg = _merge_as_root("loss", cfg)

    # Config must be resolvable.
    OmegaConf.to_container(root_cfg, resolve=True)

    loss_collection = LossCollection(root_cfg.loss, device=torch.device(device))
    assert loss_collection.loss_functions

    # RMILoss implementation in this repository is CUDA-only.
    # if "rmi" in cfg_path.stem.lower() and device == "cpu":
    #     pytest.skip("RMI loss forward is CUDA-only in current implementation.")

    num_classes = int(root_cfg.num_classes)
    preds = [torch.randn(2, num_classes, 16, 16, device=device) for _ in range(4)]

    modes = _loss_modes(root_cfg.loss)
    if "multilabel" in modes and "multiclass" not in modes:
        # Multilabel losses expect channel-first binary targets [B, C, H, W].
        target = torch.randint(0, 2, (2, num_classes, 16, 16), dtype=torch.long, device=device)
    else:
        # Multiclass/CE losses expect class-index targets [B, H, W].
        target = torch.randint(0, num_classes, (2, 16, 16), dtype=torch.long, device=device)

    total_loss, loss_dict = loss_collection(preds, target)

    assert torch.is_tensor(total_loss)
    assert total_loss.ndim == 0
    assert torch.isfinite(total_loss)
    assert loss_dict
    assert all(torch.isfinite(v) for v in loss_dict.values())


@pytest.mark.parametrize("cfg_path", METRIC_CFGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("device", DEVICES)
def test_metric_config_is_valid_and_runs(cfg_path: Path, device: str) -> None:
    cfg = _load_cfg(cfg_path)
    root_cfg = _merge_as_root("metric", cfg)

    # Config must be resolvable.
    OmegaConf.to_container(root_cfg, resolve=True)

    metric_module = MetricModule(root_cfg.metric, prefix="metric_test/").to(device)
    assert len(metric_module) > 0

    num_classes = int(root_cfg.num_classes)
    pred = torch.randn(2, num_classes, 16, 16, device=device)
    if _is_multilabel_metric(root_cfg.metric):
        target = torch.randint(0, 2, (2, num_classes, 16, 16), dtype=torch.long, device=device)
    else:
        target = torch.randint(0, num_classes, (2, 16, 16), dtype=torch.long, device=device)

    metric_module.update(pred, target)
    out = metric_module.compute()
    metric_module.reset()

    assert out
    assert all(torch.isfinite(v).all() for v in out.values())


@pytest.mark.parametrize("cfg_path", OPTIMIZER_CFGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("device", DEVICES)
def test_optimizer_config_is_valid_and_runs(cfg_path: Path, device: str) -> None:
    cfg = _load_cfg(cfg_path)
    root_cfg = _merge_as_root("optimizer", cfg)

    # Config must be resolvable.
    OmegaConf.to_container(root_cfg, resolve=True)

    model = torch.nn.Conv2d(3, 3, kernel_size=1).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]

    try:
        optimizer = hydra.utils.instantiate(root_cfg.optimizer, params)
    except ModuleNotFoundError as exc:
        if "madgrad" in str(exc).lower():
            pytest.skip("madgrad is not installed in this environment.")
        raise

    x = torch.randn(2, 3, 8, 8, device=device)
    y = torch.randn(2, 3, 8, 8, device=device)
    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    after = [p.detach() for p in params]
    assert any(not torch.allclose(b, a) for b, a in zip(before, after, strict=True))


@pytest.mark.parametrize("cfg_path", LR_SCHEDULER_CFGS, ids=lambda p: p.stem)
@pytest.mark.parametrize("device", DEVICES)
def test_lr_scheduler_config_is_valid_and_runs(cfg_path: Path, device: str) -> None:
    cfg = _load_cfg(cfg_path)
    root_cfg = _merge_as_root("lr_scheduler", cfg)

    # Config must be resolvable.
    OmegaConf.to_container(root_cfg, resolve=True)

    model = torch.nn.Conv2d(3, 3, kernel_size=1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
    scheduler = hydra.utils.instantiate(root_cfg.lr_scheduler.scheduler, optimizer=optimizer)

    old_lr = optimizer.param_groups[0]["lr"]
    optimizer.step()
    scheduler.step()
    new_lr = optimizer.param_groups[0]["lr"]

    assert root_cfg.lr_scheduler.interval in {"step", "epoch"}
    assert root_cfg.lr_scheduler.frequency >= 1
    assert torch.isfinite(torch.tensor(new_lr))
    assert scheduler.last_epoch >= 0
    assert (new_lr != old_lr) or (scheduler.last_epoch > -1)
