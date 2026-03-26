import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from semantic_segmentation.modules.targetmodule import TargetModule
from semantic_segmentation.modules.utils import build_targetmodule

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
NUM_CLASSES = 5
Target_SIZE = (46, 96)
SEMSEG_CONFIG = OmegaConf.create(
    {
        "model": {
            "init": {
                "_target_": "tests.test_utils.DummyModel",
                "num_classes": NUM_CLASSES,
            }
        },
        "optimizer": {
            "_target_": "torch.optim.SGD",
            "lr": 0.01,
            "momentum": 0.0,
            "weight_decay": 0.0,
        },
        "lr_scheduler": {
            "interval": "epoch",
            "frequency": 1,
            "scheduler": {
                "_target_": "torch.optim.lr_scheduler.PolynomialLR",
                "total_iters": 4,
                "power": 0.9,
            },
        },
        "loss": {
            "_target_": "tests.test_utils.DummyLoss",
        },
        "metric": {
            "_target_": "tests.test_utils.DummyMetric",
        },
        "inference": {
            "mode": "batch_parallel",
            "transform": {
                "_target_": "albumentations.Compose",
                "transforms": [{"_target_": "albumentations.pytorch.ToTensorV2"}],
            },
            "batch_size": {"train": 2, "val": 2, "test": 2},
            "num_classes": NUM_CLASSES,
            "target_size": Target_SIZE,
            "policy": "resize",
            "use_patch_inference": True,
            "use_tta": True,
            "scales": [0.5, 1, 2],
            "h_flip": True,
            "v_flip": True,
        },
        "num_classes": NUM_CLASSES,
        "pretrained": False,
    }
)


@pytest.mark.parametrize("cfg", [SEMSEG_CONFIG])
@pytest.mark.parametrize("device", DEVICES)
def test_targetmodule(cfg, device):
    tm = build_targetmodule(cfg)
    tm = tm.to(device=device)
    assert isinstance(tm, TargetModule)
    tm.setup(None)
    tm.configure_optimizers()

    x = torch.randn(2, 3, 64, 128, device=device)
    pred = tm.forward(x)
    assert list(pred["out"].shape) == [x.shape[0], NUM_CLASSES, x.shape[2], x.shape[3]]

    pred = tm.forward_tta(x, [0.5, 1, 2], True, True)
    assert list(pred["out"].shape) == [x.shape[0], NUM_CLASSES, x.shape[2], x.shape[3]]

    x_l = [torch.randn(3, 64, 128, device=device), torch.randn(3, 32, 156, device=device)]
    for mode in ["crop_pad", "resize", "resize_short_crop"]:
        tm.inference_cfg.policy = mode
        pred_l = tm.forward_batch_parallel(x_l)
        for p_i, x_i in zip(pred_l, x_l, strict=False):
            assert list(p_i.shape) == [NUM_CLASSES, x_i.shape[1], x_i.shape[2]]

    tm.on_test_epoch_start()
    x = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
    for mode in ["crop_pad", "resize", "resize_short_crop"]:
        tm.inference_cfg.policy = mode
        pred = tm.forward_patch_parallel(x)
        assert list(pred.shape) == [1, NUM_CLASSES, x.shape[0], x.shape[1]]
