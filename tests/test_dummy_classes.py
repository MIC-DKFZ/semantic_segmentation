from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from tests.test_utils import (  # noqa: E402
    DummyFileManager,
    DummyImageLoader,
    DummyLoss,
    DummyMetric,
    DummyModel,
    DummyMultilabelLoader,
    DummySemSegLoader,
)


def test_dummy_file_manager_length_and_paths():
    fm = DummyFileManager(length=7)

    assert len(fm) == 7

    first = fm[0]
    assert isinstance(first, Path) or isinstance(first, str)
    assert Path(first).suffix == ".png"

    all_paths = list(fm)
    assert len(all_paths) == 7
    assert all(Path(p).suffix == ".png" for p in all_paths)


def test_dummy_image_loader_returns_expected_shape_and_meta():
    loader = DummyImageLoader(h=10, w=12, c=3)

    image, meta = loader("/tmp/example.png")

    assert image.shape == (10, 12, 3)
    assert np.issubdtype(image.dtype, np.integer)


def test_dummy_semseg_loader_returns_expected_shape_and_range():
    classes = 9
    loader = DummySemSegLoader(h=14, w=8, classes=classes)

    label, meta = loader("/tmp/example.png")

    assert label.shape == (14, 8)
    assert np.min(label) >= 0
    assert np.max(label) < classes


def test_dummy_multilabel_loader_returns_expected_shape_and_binary_values():
    classes = 6
    loader = DummyMultilabelLoader(h=7, w=11, classes=classes)

    label, meta = loader("/tmp/example.png")
    label = np.asarray(label)

    assert label.shape == (classes, 7, 11)
    assert np.min(label) >= 0
    assert np.max(label) <= 1


@pytest.mark.parametrize(
    "device",
    [
        pytest.param(torch.device("cpu"), id="cpu"),
        pytest.param(
            torch.device("cuda"),
            id="cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
        ),
    ],
)
def test_dummy_model_forward_and_backward(device: torch.device):
    num_classes = 5
    model = DummyModel(num_classes=num_classes).to(device)
    model.train()

    x = torch.randn(2, 3, 16, 20, device=device)
    out = model(x)

    assert isinstance(out, torch.Tensor)
    assert list(out.shape) == [2, num_classes, 16, 20]
    assert out.device.type == device.type

    loss = out.mean()
    loss.backward()

    has_grad = any(p.grad is not None for p in model.parameters())
    assert has_grad


def test_dummy_loss_returns_scalar_and_backpropagates():
    loss_fn = DummyLoss()
    pred = torch.randn(2, 5, 16, 20, requires_grad=True)
    target = torch.randint(0, 5, (2, 16, 20), dtype=torch.long)

    loss = loss_fn(pred, target)

    assert isinstance(loss, torch.Tensor)
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()
    assert pred.grad is not None


def test_dummy_metric_updates_and_computes():
    metric = DummyMetric(return_list=False)
    preds = torch.randn(2, 5, 8, 10)
    target = torch.randint(0, 5, (2, 8, 10), dtype=torch.long)

    metric.update(preds, target)
    value = metric.compute()

    assert isinstance(value, dict)
    assert "DummyMetric" in value
    assert isinstance(value["DummyMetric"], torch.Tensor)
    assert value["DummyMetric"].ndim == 0
    assert torch.isfinite(value["DummyMetric"])

    metric_list = DummyMetric(return_list=True)
    metric_list.update(preds, target)
    value_list = metric_list.compute()

    assert isinstance(value_list, torch.Tensor)
    assert value_list.shape == (2,)
    assert torch.all(torch.isfinite(value_list))
