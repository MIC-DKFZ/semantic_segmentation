import json
from pathlib import Path
from typing import Any, TypeAlias, Union, cast

import hydra
import numpy as np
import pandas as pd
import torch
from lightning import LightningModule
from numpy.typing import ArrayLike
from omegaconf import DictConfig
from torch import Tensor
from torch.utils.data import DataLoader
from torchmetrics import MetricCollection

from semantic_segmentation.augmentations.inference_engine import InferenceEngine
from semantic_segmentation.criterion.loss_collection import LossCollection
from semantic_segmentation.datasets.patch_dataset import Patch_Dataset
from semantic_segmentation.lightning_utils.logging import RankedLogger
from semantic_segmentation.metrics.metric_logger import MetricLogger
from semantic_segmentation.metrics.utils import MetricModule, get_metric_tracker
from semantic_segmentation.utils.patchly_utils import get_aggregator, get_sampler

log = RankedLogger(__name__, rank_zero_only=True)

BATCH: TypeAlias = tuple[Tensor, Tensor, dict[str, Any]]
BATCH_PARALLEL: TypeAlias = tuple[list[Tensor], list[Tensor], list[dict[str, Any]]]
PATCH_PARALLEL: TypeAlias = tuple[ArrayLike, ArrayLike, dict[str, Any]]


def first_from_dict(dictionary: dict[str, torch.Tensor] | torch.Tensor) -> torch.Tensor:
    """Return first Item from Dict.

    Args:
      dictionary (dict): Input Dict

    Returns:
        Any: first item
    """
    if isinstance(dictionary, dict):
        return list(dictionary.values())[0]
    else:
        return dictionary


class TargetModule(LightningModule):
    def __init__(
        self,
        model: DictConfig,
        optimizer: DictConfig,
        lr_scheduler: DictConfig | None,
        loss: DictConfig,
        metric: DictConfig,
        inference: DictConfig,
        *args,
        **kwargs,
    ):
        """Initialize the LightningModule

        Args:
            model_cfg: Hydra config for the model architecture.
            optimizer_cfg: Hydra config for the optimizer.
            scheduler_cfg: Optional Hydra config for the learning rate scheduler.
            loss_cfg: Hydra config defining the loss collection.
            metric_cfg: Hydra config for the evaluation metrics.
        """
        super().__init__()
        self.save_hyperparameters(logger=False)
        self.model = self.build_model(model)
        self.optimizer_cfg = optimizer
        self.scheduler_cfg = lr_scheduler
        self.loss_cfg = loss
        self.metric_cfg = metric
        self.inference_cfg = inference

        # Setup Metric behaviour
        self.metric_mode = self.metric_cfg.get("mode", "max")
        self.metric_on_train = self.metric_cfg.get("on_train", False)
        _metric_target_interval = self.metric_cfg.get("target_interval", "step")
        _target_metric_name = self.metric_cfg.get("target_metric")
        self.metric_logger = MetricLogger(self, _target_metric_name, _metric_target_interval)

    def build_model(self, cfg: DictConfig) -> torch.nn.Module:
        """Instantiates the model from config."""
        return hydra.utils.instantiate(cfg.init)

    def build_criterion(self, cfg: DictConfig) -> LossCollection:
        """Instantiates the loss function(s) from config."""
        return LossCollection(cfg, self.device)

    def setup(self, stage: str | None = None) -> None:
        """Set up metrics depending on training stage."""
        self.criterion = self.build_criterion(self.loss_cfg)
        if stage in (None, "fit"):
            self.metric_train = (
                MetricModule(self.metric_cfg, prefix="metric_train/")
                if self.metric_on_train
                else None
            )

        if stage in (None, "fit", "validate"):
            self.metric_val = MetricModule(self.metric_cfg, prefix="metric_val/")
            self.metric_val_best = get_metric_tracker(
                target_metric=self.metric_logger.get_target_name("val"),
                name=self.metric_logger.get_target_name(),
                mode=self.metric_mode,
            )

        if stage in (None, "test"):
            self.metric_test = MetricModule(self.metric_cfg, prefix="metric_test/")
            self.inf_engine = InferenceEngine()

    def configure_optimizers(self) -> Union[torch.optim.Optimizer, dict[str, Any]]:
        """Configures the optimizer and (optionally) the scheduler."""
        optimizer = hydra.utils.instantiate(
            self.optimizer_cfg,
            filter(lambda p: p.requires_grad, self.parameters()),
        )
        if self.scheduler_cfg is None:
            return optimizer
        else:
            scheduler = hydra.utils.instantiate(self.scheduler_cfg.scheduler, optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "interval": self.scheduler_cfg.get("interval", "epoch"),
                    "frequency": self.scheduler_cfg.get("frequency", 1),
                },
            }

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Forward pass through the model."""
        y = self.model(x)
        if not isinstance(y, dict):
            y = {"out": y}
        return y

    def forward_tta(
        self,
        x: torch.Tensor,
        scales: list[float] | None = None,
        h_flip: bool | None = None,
        v_flip: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Applies Test-Time Augmentation (TTA) to the input tensor and returns aggregated
        predictions.

        Args:
            x (torch.Tensor): Input tensor to augment.
            resize (Optional[Tuple[int, int]], optional): Target size for resizing before further processing.
            scales (Optional[List[float]], optional): Scaling factors for input augmentation.
            h_flip (Optional[bool], optional): Whether to horizontally flip the input.
            v_flip (Optional[bool], optional): Whether to vertically flip the input.
            patchwise (bool, optional): Whether to process the input in patches. Defaults to False.
            patch_size (Optional[Tuple[int, int]], optional): Size of the patches for patchwise processing.
            overlap (float, optional): Overlap fraction between patches. Defaults to 0.5.
            weights (str, optional): Weighting method for combining patch predictions. Defaults to "gaussian".

        Returns:
            Dict[str, torch.Tensor]: Augmented output tensor under the key "out".
        """

        # --- 0. Configuration --- #
        flip_dims: list[tuple[int, ...]] = [()]
        if h_flip:
            flip_dims.append((3,))
        if v_flip:
            flip_dims.append((2,))
        if h_flip and v_flip:
            flip_dims.append((2, 3))
        scales = scales if scales is not None else [1]

        # --- 1. Scale Forward --- #
        pred = None
        for scale in scales:
            # x_scale = x.to(self.device, non_blocking=True)
            _scale_fw, _scale_bw = self.inf_engine.scale_params(x.shape, scale)
            x_scale = self.inf_engine.scale_fw(x, _scale_fw)
            # --- 8. Flip Forward --- #
            pred_scale = None
            for flip_dim in flip_dims:
                _flip_fw, _flip_bw = self.inf_engine.flip_params(flip_dim)
                x_flip = self.inf_engine.flip_fw(x_scale, _flip_fw)
                # --- 9. Model Inference --- #
                pred_flip = first_from_dict(self(x_flip))
                del x_flip
                # --- 8. Flip Backward --- #
                pred_flip = self.inf_engine.flip_bw(pred_flip, _flip_bw)
                pred_scale = self.inf_engine.aggregate_prediction(pred_scale, pred_flip)
                del pred_flip
            del x_scale
            pred_scale = self.inf_engine.reduce_prediction(pred_scale, len(flip_dims))
            # --- 3. Scale Backward --- #
            pred_scale = self.inf_engine.scale_bw(pred_scale, _scale_bw)
            pred = self.inf_engine.aggregate_prediction(pred, pred_scale)
            del pred_scale
        pred = self.inf_engine.reduce_prediction(pred, len(scales))

        # ---  Return --- #
        return {"out": pred}

    def forward_batch_parallel(self, x_l: list[Tensor]) -> list[Tensor]:
        target_size = self.inference_cfg.get("target_size", None)
        policy = self.inference_cfg.get("policy", None)

        # 1. Forward: Resize
        params = (
            self.inf_engine.resize_params(xi.shape, target_size, policy, is_torch=True)
            for xi in x_l
        )
        resize_fw, resize_bw = zip(*params, strict=False)
        x_l = [
            self.inf_engine.resize_fw(xi, params)
            for xi, params in zip(x_l, resize_fw, strict=False)
        ]
        # 2. Forward: Pad_Crop
        params = (
            self.inf_engine.pad_crop_params(xi.shape, target_size, policy, is_torch=True)
            for xi in x_l
        )
        pad_crop_fw, pad_crop_bw = zip(*params, strict=False)
        x_l = [
            self.inf_engine.pad_crop_fw(xi, params)
            for xi, params in zip(x_l, pad_crop_fw, strict=False)
        ]

        # 3. Forward: Make samples uniform shape
        max_shape = np.max([xi.shape for xi in x_l], axis=0)[-2:]
        params = (
            self.inf_engine.pad_crop_params(xi.shape, max_shape, "crop_pad", is_torch=True)
            for xi in x_l
        )
        uniform_fw, uniform_bw = zip(*params, strict=False)
        x_l = [
            self.inf_engine.pad_crop_fw(xi, params)
            for xi, params in zip(x_l, uniform_fw, strict=False)
        ]

        # 4. Forward: Stack to single Tensor
        x: Tensor = torch.stack(x_l)

        del x_l
        # 5. Patch Based Inference
        if (
            max_shape[0] == target_size[0] and max_shape[1] == target_size[1]
        ) or not self.inference_cfg.get("use_patch_inference", True):
            # 5.1 Only do patch based when image is larger than target_size
            if self.inference_cfg.get("use_tta", False):
                # 5.1.1 Do inference with TTA
                pred = self.forward_tta(
                    x,
                    scales=self.inference_cfg.get("scales", [1]),
                    h_flip=self.inference_cfg.get("h_flip", False),
                    v_flip=self.inference_cfg.get("v_flip", False),
                )
            else:
                # 5.1.2 Do inference without TTA
                pred = self.forward(x)
        else:
            # 5.2 Do Patch based inference
            sampler = get_sampler(
                image=x, patch_size=target_size, chunk_size=None, overlap=0.5, spatial_first=False
            )
            bs, _, w, h = x.shape
            arr = torch.zeros([bs, self.inference_cfg.num_classes, w, h], device=self.device)
            aggregator = get_aggregator(
                sampler=sampler,
                arr=arr,
                device=str(self.device),
                softmax_dim=None,
                has_batch_dim=False,
            )
            # 5.3 Sample Patches
            for patch, bbox in sampler:
                if not patch.is_floating_point():
                    patch = patch.float()
                if self.inference_cfg.get("use_tta", False):
                    # 5.3.1 Do inference with TTA
                    pred_patch = self.forward_tta(
                        patch,
                        scales=self.inference_cfg.get("scales", [1]),
                        h_flip=self.inference_cfg.get("h_flip", False),
                        v_flip=self.inference_cfg.get("v_flip", False),
                    )
                else:
                    # 5.3.2 Do inference without TTA
                    pred_patch = self.forward(patch)
                del patch
                pred_patch = first_from_dict(pred_patch).detach()
                aggregator.append(pred_patch, bbox)
                del pred_patch
            # 5.3 Aggregate Patch Prediction
            pred = {"out": aggregator.get_output(inplace=True)}

        # -4. Backward: Back to list
        pred_l: list[Tensor] = list(first_from_dict(pred))
        # del pred

        # -3. Backward: Make samples original shape
        pred_l = [
            self.inf_engine.pad_crop_bw(xi, params)
            for xi, params in zip(pred_l, uniform_bw, strict=False)
        ]

        # -2. Backward: Pad_Crop
        pred_l = [
            self.inf_engine.pad_crop_bw(xi, params)
            for xi, params in zip(pred_l, pad_crop_bw, strict=False)
        ]
        # -1. Backward: Resize
        pred_l = [
            self.inf_engine.resize_bw(xi, params)
            for xi, params in zip(pred_l, resize_bw, strict=False)
        ]

        return pred_l

    def forward_patch_parallel(self, x: ArrayLike) -> Tensor:
        target_size = self.inference_cfg.get("target_size", None)
        policy = self.inference_cfg.get("policy", None)

        resize_fw, resize_bw = self.inf_engine.resize_params(x.shape, target_size, policy)
        pad_crop_fw, pad_crop_bw = self.inf_engine.pad_crop_params(x.shape, target_size, policy)

        # Preprocessing Forward
        x = self.inf_engine.resize_fw(x, resize_fw)
        x = self.inf_engine.pad_crop_fw(x, pad_crop_fw)
        if (
            x.shape[0] == target_size[0] and x.shape[1] == target_size[1]
        ):  # or not self.inference_cfg.get("use_patch_inference", True):
            x = self.test_transform(image=x)["image"].to(self.device)
            assert isinstance(
                x, torch.Tensor
            ), f"expect a torch.Tensor, got {type(x)}, adopt your test transforms"
            if not x.is_floating_point():
                x = x.float()
            if self.inference_cfg.get("use_tta", False):
                pred = self.forward_tta(
                    x.unsqueeze(0),
                    scales=self.inference_cfg.get("scales", [1]),
                    h_flip=self.inference_cfg.get("h_flip", False),
                    v_flip=self.inference_cfg.get("v_flip", False),
                )
            else:
                pred = self.forward(x.unsqueeze(0))
        else:
            sampler = get_sampler(
                image=x,
                patch_size=target_size,
                chunk_size=None,
                overlap=0.5,
                spatial_first=True,
            )

            aggregator = get_aggregator(
                sampler=sampler,
                arr=torch.zeros(
                    [self.inference_cfg.num_classes, *x.shape[0:2]], device=self.device
                ),
                device=str(self.device),
                softmax_dim=None,
                has_batch_dim=True,
            )

            patch_ds = Patch_Dataset(sampler, self.test_transform)
            patch_lo = DataLoader(
                patch_ds,
                batch_size=self.test_batch_size,
                num_workers=10,
                shuffle=False,
                pin_memory=True,
                persistent_workers=True,
            )
            for patch, bbox in patch_lo:
                patch = patch.float().to(self.device)

                if self.inference_cfg.get("use_tta", False):
                    pred_patch = self.forward_tta(
                        patch,
                        scales=self.inference_cfg.get("scales", [1]),
                        h_flip=self.inference_cfg.get("h_flip", False),
                        v_flip=self.inference_cfg.get("v_flip", False),
                    )
                else:
                    pred_patch = self.forward(patch)

                pred_patch = first_from_dict(pred_patch).detach()

                aggregator.append(pred_patch, bbox)
            pred = {"out": aggregator.get_output(inplace=True).unsqueeze(0)}
        pred_t: Tensor = first_from_dict(pred)

        # Preprocessing Backward
        pred_t = self.inf_engine.resize_bw(pred_t, resize_bw)
        pred_t = self.inf_engine.pad_crop_bw(pred_t, pad_crop_bw)

        return pred_t

    def log_epoch(self, name: str, value: torch.Tensor, **kwargs: Any) -> None:
        """Log a single scalar metric by the current epoch instead of step"""
        self.log_dict(
            {
                name: value,
                "step": torch.tensor(self.current_epoch, dtype=torch.float32, device=self.device),
            },
            sync_dist=self.trainer.num_devices > 1,
            **kwargs,
        )

    # --- On Epoch Start Configuration --- #
    def on_test_epoch_start(self) -> None:

        self.test_metric_log: list[dict[str, torch.Tensor]] = []  # TODO DDP conform
        self.test_transform = hydra.utils.instantiate(self.inference_cfg.transform)
        batch_size = self.inference_cfg.batch_size
        if isinstance(batch_size, DictConfig | dict):
            batch_size = batch_size["test"] if "test" in batch_size else first_from_dict(batch_size)
        self.test_batch_size = batch_size

    def on_predict_start(self) -> None:
        self.inf_engine = InferenceEngine()

    # --- Step Configuration --- #
    def _base_step_loss(self, pred, target, stage, batch_size=None):
        # Compute and Log Loss
        loss, loss_dict = self.criterion(pred, target)
        if not self.trainer.sanity_checking:
            self.log(
                f"loss/{stage}",
                loss,
                on_step=False,
                on_epoch=True,
                sync_dist=self.trainer.num_devices > 1,
                batch_size=batch_size,
            )
            for key, value in loss_dict.items():
                self.log(
                    f"loss_{stage}/{key}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=self.trainer.num_devices > 1,
                    batch_size=batch_size,
                )
        return loss, loss_dict

    def _base_step_metric(self, pred, target, metric, batch_size=None):
        if metric is None:
            return None
        else:
            pred = first_from_dict(pred)
            result = metric(pred, target)
            self.metric_logger.log_metric(
                result, postfix="_step", on_step=False, on_epoch=True, batch_size=batch_size
            )
            return result

    def training_step(self, batch: BATCH, batch_idx: int) -> torch.Tensor:
        """Run a training step."""
        x, target, meta = batch
        pred = self(x)
        loss, _ = self._base_step_loss(pred, target, "train")
        _ = self._base_step_metric(pred, target, self.metric_train)
        return loss

    def validation_step(self, batch: BATCH, batch_idx: int) -> torch.Tensor:
        """Run a validation step."""
        x, target, meta = batch

        pred = self(x)
        loss, _ = self._base_step_loss(pred, target, "val")
        _ = self._base_step_metric(pred, target, self.metric_val)
        return loss

    @torch.inference_mode()
    def test_step(self, batch: BATCH_PARALLEL | PATCH_PARALLEL, batch_idx: int) -> torch.Tensor:
        """Run a test step."""
        if self.inference_cfg.get("mode", "batch_parallel") == "batch_parallel":
            x_l, target_l, meta_l = cast(BATCH_PARALLEL, batch)
            # x_l: list[Tensor]
            # target_l: list[Tensor]
            # meta_l: list[dict[str, Any]]

            pred_l: list[Tensor] = self.forward_batch_parallel(x_l)

            loss_batch = []
            for p, t, m in zip(pred_l, target_l, meta_l, strict=False):
                p = p.unsqueeze(0)
                t = t.unsqueeze(0).to(device=p.device)
                loss, _ = self._base_step_loss(p, t, "test", batch_size=1)
                metric = self._base_step_metric(p, t, self.metric_test, batch_size=1)
                loss_batch.append(loss)

                res = {"file_name": m["file_name"]}
                for k, v in metric.items():
                    res[k.replace("metric_test/", "")] = v.detach().cpu().item()
                self.test_metric_log.append(res)

            return torch.stack(loss_batch).mean()
        else:
            x, target, meta = cast(PATCH_PARALLEL, batch)
            # x: ArrayLike
            # target: ArrayLike
            # meta: dict[str, Any]

            pred: Tensor = self.forward_patch_parallel(x)

            target = torch.from_numpy(target)
            target = target.to(device=pred.device).unsqueeze(0)
            loss, _ = self._base_step_loss(pred, target, "test", batch_size=1)
            metric = self._base_step_metric(pred, target, self.metric_test, batch_size=1)

            res = {"file_name": meta["file_name"]}
            for k, v in metric.items():
                res[k.replace("metric_test/", "")] = v.detach().cpu().item()
            self.test_metric_log.append(res)

            return loss

    @torch.inference_mode()
    def predict_step(self, batch, batch_idx: int) -> Tensor | list[Tensor]:
        """Run a test step."""
        if self.inference_cfg.get("mode", "batch_parallel") == "batch_parallel":
            x_l, meta_l = batch
            # x_l: list[Tensor]
            # target_l: list[Tensor]
            # meta_l: list[dict[str, Any]]
            return self.forward_batch_parallel(x_l)  # list[Tensor]

        else:
            x, meta = batch
            # x: ArrayLike
            # target: ArrayLike
            # meta: dict[str, Any]
            return self.forward_patch_parallel(x)  # Tensor

    # --- On Epoch End Configuration --- #

    def _base_on_epoch_end(self, metric: MetricCollection | None) -> None:
        """Log epoch-end metric values and reset."""
        if metric is not None:
            result = metric.compute()  # 1. Compute Metric
            self.metric_logger.log_metric(result, postfix="_epoch")  # 2. Log Metric
            metric.reset()  # 3. Reset Metric

    def on_train_epoch_end(self) -> None:
        """Handle training-specific end-of-epoch logic."""
        self._base_on_epoch_end(self.metric_train)

    def on_validation_epoch_end(self) -> None:
        """Handle validation-specific end-of-epoch logic."""
        self._base_on_epoch_end(self.metric_val)
        self.metric_logger.log_best_metric(self.trainer.logged_metrics, self.metric_val_best)
        if self.trainer.is_global_zero:
            self.metric_logger.log_to_file(self.trainer.logged_metrics, file_name="metric_log_val")

    def on_test_epoch_end(self) -> None:
        """Handle test-specific end-of-epoch logic."""
        self._base_on_epoch_end(self.metric_test)

        # out_dir = Path(HydraConfig.get().runtime.output_dir)
        out_dir = Path(self.trainer.logger.save_dir)

        metric_dict = {
            k.replace("metric_test/", ""): v.item()
            for k, v in self.trainer.logged_metrics.items()
            if k.startswith("metric_test/")
        }
        if self.trainer.is_global_zero:
            with (out_dir / "metric_log_test.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(metric_dict, ensure_ascii=False) + "\n")

            df = pd.DataFrame(self.test_metric_log)
            df.to_csv(out_dir / "test_results.csv", index=False)
