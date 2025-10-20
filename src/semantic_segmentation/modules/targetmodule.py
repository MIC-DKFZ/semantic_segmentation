from typing import Any, Union

import hydra
import torch
from lightning import LightningModule
from omegaconf import DictConfig
from torchmetrics import MetricCollection

from semantic_segmentation.criterion.loss_collection import LossCollection
from semantic_segmentation.lightning_utils.logging import RankedLogger
from semantic_segmentation.metrics.core import (
    MetricLogger,
    MetricModule,
    get_metric_tracker,
)

log = RankedLogger(__name__, rank_zero_only=True)


class TargetModule(LightningModule):
    def __init__(
        self,
        model_cfg: DictConfig,
        optimizer_cfg: DictConfig,
        scheduler_cfg: DictConfig | None,
        loss_cfg: DictConfig,
        metric_cfg: DictConfig,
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
        self.criterion = self.build_criterion(loss_cfg)

        self.metric_cfg = metric_cfg
        self.metric_mode = self.metric_cfg.get("mode", "max")
        self.metric_on_train = self.metric_cfg.get("on_train", False)

        _metric_target_interval = self.metric_cfg.get("target_interval", "step")
        _target_metric_name = self.metric_cfg.get("target_metric")
        self.metric_logger = MetricLogger(self, _target_metric_name, _metric_target_interval)

        self.optimizer_cfg = optimizer_cfg
        self.scheduler_cfg = scheduler_cfg

    def build_model(self, cfg: DictConfig) -> torch.nn.Module:
        """Instantiates the model from config."""
        return hydra.utils.instantiate(cfg)

    def build_criterion(self, cfg: DictConfig) -> LossCollection:
        """Instantiates the loss function(s) from config."""
        return LossCollection(cfg)

    def setup(self, stage: str | None = None) -> None:
        """Set up metrics depending on training stage."""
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

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Forward pass through the model."""
        y = self.model(x)
        return y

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

    # --- Step Configuration --- #

    def _base_step(self, batch: Any, metric: MetricCollection | None, stage: str) -> torch.Tensor:
        """Shared logic for training/validation/test steps."""
        x, target, meta = batch
        pred = self(x)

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

        # Update and (Optional) Log Metric
        if metric is not None:
            result = metric(pred, target)
            self.metric_logger.log_metric(result, postfix="_step", on_step=False, on_epoch=True)

        return loss

    def training_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Run a training step."""
        return self._base_step(batch, self.metric_train, "train")

    def validation_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Run a validation step."""
        return self._base_step(batch, self.metric_val, "val")

    def test_step(self, batch: Any, batch_idx: int) -> torch.Tensor:
        """Run a test step."""
        return self._base_step(batch, self.metric_test, "test")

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
        self.metric_logger.log_to_file(self.trainer.logged_metrics)

    def on_test_epoch_end(self) -> None:
        """Handle test-specific end-of-epoch logic."""
        self._base_on_epoch_end(self.metric_test)
