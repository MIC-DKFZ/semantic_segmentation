import json
from pathlib import Path
from typing import Any, Union

import hydra
import pandas as pd
import torch
from hydra.core.hydra_config import HydraConfig
from lightning import LightningModule
from omegaconf import DictConfig
from torchmetrics import MetricCollection

from semantic_segmentation.augmentations.tta_module import TTAModule
from semantic_segmentation.criterion.loss_collection import LossCollection
from semantic_segmentation.lightning_utils.logging import RankedLogger
from semantic_segmentation.metrics.metric_logger import MetricLogger
from semantic_segmentation.metrics.utils import MetricModule, get_metric_tracker

log = RankedLogger(__name__, rank_zero_only=True)


def first_from_dict(dictionary: dict | Any) -> Any:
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
        model_cfg: DictConfig,
        optimizer_cfg: DictConfig,
        scheduler_cfg: DictConfig | None,
        loss_cfg: DictConfig,
        metric_cfg: DictConfig,
        inference_cfg: DictConfig | None,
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

        self.model = self.build_model(model_cfg)

        self.loss_cfg = loss_cfg

        self.metric_cfg = metric_cfg
        self.metric_mode = self.metric_cfg.get("mode", "max")
        self.metric_on_train = self.metric_cfg.get("on_train", False)

        _metric_target_interval = self.metric_cfg.get("target_interval", "step")
        _target_metric_name = self.metric_cfg.get("target_metric")
        self.metric_logger = MetricLogger(self, _target_metric_name, _metric_target_interval)

        self.optimizer_cfg = optimizer_cfg
        self.scheduler_cfg = scheduler_cfg

        self.inference_cfg = inference_cfg if inference_cfg is not None else {}

    def build_model(self, cfg: DictConfig) -> torch.nn.Module:
        """Instantiates the model from config."""
        if "_target_" in cfg:
            return hydra.utils.instantiate(cfg)
        else:

            return hydra.utils.instantiate(cfg.model)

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
            y = {"out", y}
        return y

    def forward_tta(
        self,
        x: torch.Tensor,
        scales: list[float] | None = None,
        h_flip: bool | None = None,
        v_flip: bool | None = None,
        *args,
        **kwargs,
    ) -> Union[dict[str, torch.Tensor], list[dict[str, torch.Tensor]]]:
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
        # flip_dims = [tuple()]
        flip_dims: list[tuple[int, ...]] = [()]
        if h_flip:
            flip_dims.append((3,))
        if v_flip:
            flip_dims.append((2,))
        if h_flip and v_flip:
            flip_dims.append((2, 3))
        scales = scales if scales is not None else [1]

        tta_module = TTAModule()

        # --- 1. Scale Forward --- #
        pred = None
        for scale in scales:
            scale_fwd, scale_bwd = tta_module.get_scale_config(x, scale)
            x_scale = scale_fwd(x)
            # --- 8. Flip Forward --- #
            pred_scale = None
            for flip_dim in flip_dims:
                flip_fwd, flip_bwd = tta_module.get_flip_config(flip_dim)
                x_flip = flip_fwd(x_scale)

                # --- 9. Model Inference --- #
                pred_flip = first_from_dict(self(x_flip))

                # --- 8. Flip Backward --- #
                pred_flip = flip_bwd(pred_flip)
                pred_scale = tta_module.aggregate_prediction(pred_scale, pred_flip)
            pred_scale = tta_module.reduce_prediction(pred_scale, len(flip_dims))

            # --- 3. Scale Backward --- #
            pred_scale = scale_bwd(pred_scale)
            pred = tta_module.aggregate_prediction(pred, pred_scale)
        pred = tta_module.reduce_prediction(pred, len(scales))

        # ---  Return --- #
        return {"out": pred}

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
        self.test_metric_log: list[dict[str, torch.Tensor]] = []

    # --- Step Configuration --- #
    def _base_step_loss(self, pred, target, stage):
        # Compute and Log Loss
        loss, loss_dict = self.criterion(pred, target)
        if not self.trainer.sanity_checking:
            self.log(
                f"loss/{stage}",
                loss,
                on_step=False,
                on_epoch=True,
                sync_dist=self.trainer.num_devices > 1,
            )
            for key, value in loss_dict.items():
                self.log(
                    f"loss_{stage}/{key}",
                    value,
                    on_step=False,
                    on_epoch=True,
                    sync_dist=self.trainer.num_devices > 1,
                )
        return loss, loss_dict

    def _base_step_metric(self, pred, target, metric):
        if metric is None:
            return None
        else:
            pred = first_from_dict(pred)
            result = metric(pred, target)
            self.metric_logger.log_metric(result, postfix="_step", on_step=False, on_epoch=True)
            return result

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Run a training step."""
        x, target, meta = batch
        pred = self(x)
        loss, _ = self._base_step_loss(pred, target, "train")
        _ = self._base_step_metric(pred, target, self.metric_train)
        return loss

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Run a validation step."""
        x, target, meta = batch
        pred = self(x)
        loss, _ = self._base_step_loss(pred, target, "val")
        _ = self._base_step_metric(pred, target, self.metric_val)
        return loss

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Run a test step."""
        x, target, meta = batch

        if self.inference_cfg.get("tta", False):
            pred = self.forward_tta(
                x,
                scales=self.inference_cfg.get("scales", [1]),
                h_flip=self.inference_cfg.get("h_flip", False),
                v_flip=self.inference_cfg.get("v_flip", False),
            )
        else:
            pred = self(x)

        loss, _ = self._base_step_loss(pred, target, "test")

        pred = first_from_dict(pred)

        p: torch.Tensor
        t: torch.Tensor
        for p, t, file_name in zip(pred, target, meta["file_name"], strict=False):
            metric = self._base_step_metric(p.unsqueeze(0), t.unsqueeze(0), self.metric_test)
            res = {"file_name": file_name}
            for k, v in metric.items():
                res[k.replace("metric_test/", "")] = v.detach().cpu().item()  # TODO lists
            self.test_metric_log.append(res)
        return loss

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
        self.metric_logger.log_to_file(self.trainer.logged_metrics, file_name="metric_log_val")

    def on_test_epoch_end(self) -> None:
        """Handle test-specific end-of-epoch logic."""
        self._base_on_epoch_end(self.metric_test)

        out_dir = Path(HydraConfig.get().runtime.output_dir)

        metric_dict = {
            k.replace("metric_test/", ""): v.item()
            for k, v in self.trainer.logged_metrics.items()
            if k.startswith("metric_test/")
        }
        with (out_dir / "metric_log_test.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(metric_dict, ensure_ascii=False) + "\n")

        df = pd.DataFrame(self.test_metric_log)
        df.to_csv(out_dir / "test_results.csv", index=False)
