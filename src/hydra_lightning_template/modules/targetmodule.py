import json
from pathlib import Path
from typing import Any, Union

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from lightning import LightningModule
from omegaconf import DictConfig
from torchmetrics import MaxMetric, MetricCollection, MinMetric

from semantic_segmentation.criterion.loss_collection import LossCollection
from semantic_segmentation.lightning_utils.logging import RankedLogger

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
        self.metric_target = self.metric_cfg.get("target_metric")
        self.metric_target_interval = self.metric_cfg.get("target_interval", "step")
        self.metric_mode = self.metric_cfg.get("mode", "max")
        self.metric_on_train = self.metric_cfg.get("on_train", False)

        self.optimizer_cfg = optimizer_cfg
        self.scheduler_cfg = scheduler_cfg

    def build_model(self, cfg: DictConfig) -> torch.nn.Module:
        """Instantiates the model from config."""
        return hydra.utils.instantiate(cfg)

    def build_criterion(self, cfg: DictConfig) -> LossCollection:
        """Instantiates the loss function(s) from config."""
        return LossCollection(cfg)

    def build_metric(self, cfg: DictConfig) -> MetricCollection:
        """Instantiates a MetricCollection from metric config."""
        metrics = {
            name: hydra.utils.instantiate(metric_cfg)
            for name, metric_cfg in cfg.items()
            if isinstance(metric_cfg, DictConfig) and "_target_" in metric_cfg
        }
        return MetricCollection(metrics)

    def setup(self, stage: str | None = None) -> None:
        """Set up metrics depending on training stage."""
        if stage in (None, "fit"):
            if self.metric_on_train:
                self.metric_train = self.build_metric(self.metric_cfg)
            else:
                self.metric_train = None

        if stage in (None, "fit", "validate"):
            self.metric_val = self.build_metric(self.metric_cfg)
            if self.metric_mode == "min":
                self.metric_val_best = MinMetric()
            elif self.metric_mode == "max":
                self.metric_val_best = MaxMetric()
            else:
                raise NotImplementedError(f"Metric Mode {self.metric_mode} not implemented.")

        if stage in (None, "test"):
            self.metric_test = self.build_metric(self.metric_cfg)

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

    def _metric_step(
        self, result: dict[str, torch.Tensor], stage: str, interval: str, **kwargs: Any
    ) -> None:
        """Logs metrics from a MetricCollection for a given stage."""
        if self.trainer.sanity_checking:
            return

        for name, value in result.items():
            if isinstance(value, list) or value.ndim > 0:
                for i, v in enumerate(value):
                    self.log_epoch(
                        f"metric_{stage}/{name}{i}_{interval}",
                        v.float(),
                        **kwargs,
                    )
            else:

                self.log_epoch(
                    f"metric_{stage}/{name}_{interval}",
                    value.float(),
                    **kwargs,
                )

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

    def _log_best_metric(self, stage: str, metric_best: Union[MaxMetric, MinMetric]) -> None:
        """Logs the best value of a selected validation metric."""
        if not self.trainer.sanity_checking:
            metric_key = f"metric_{stage}/{self.metric_target}_{self.metric_target_interval}"
            metric_key_target = f"metric/{self.metric_target}_{self.metric_target_interval}"

            val = self.trainer.logged_metrics[metric_key]
            self.log(
                f"{metric_key_target}",
                val.float(),
                prog_bar=True,
                rank_zero_only=True,
                logger=True,
                sync_dist=self.trainer.num_devices > 1,
            )

            metric_best.update(val)
            best_val = metric_best.compute()
            self.log(
                f"{metric_key_target}_best",
                best_val.float(),
                prog_bar=True,
                rank_zero_only=True,
                logger=True,
                sync_dist=self.trainer.num_devices > 1,
            )

    def _base_step(self, batch: Any, metric: MetricCollection | None, stage: str) -> torch.Tensor:
        """Shared logic for training/validation/test steps."""
        x, target = batch
        pred = self(x)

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

        if metric is not None:
            result = metric(pred, target)
            self._metric_step(result, stage, "step", on_step=False, on_epoch=True)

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

    def _base_on_epoch_end(self, metric: MetricCollection | None, stage: str) -> None:
        """Log epoch-end metric values and reset."""
        if metric is not None:
            result = metric.compute()
            self._metric_step(result, stage, interval="epoch")
            metric.reset()

    def on_train_epoch_end(self) -> None:
        """Handle training-specific end-of-epoch logic."""
        self._base_on_epoch_end(self.metric_train, "train")

    def on_validation_epoch_end(self) -> None:
        """Handle validation-specific end-of-epoch logic."""
        self._base_on_epoch_end(self.metric_val, "val")
        self._log_best_metric("val", self.metric_val_best)
        self._log_metric()

    def on_test_epoch_end(self) -> None:
        """Handle test-specific end-of-epoch logic."""
        self._base_on_epoch_end(self.metric_test, "test")

    def _log_metric(self) -> None:

        if not self.trainer.sanity_checking:
            metric = self.trainer.logged_metrics
            metric_target_best = {
                m.replace("/metric", ""): v.detach().cpu().item()
                for m, v in metric.items()
                if m.startswith("metric/") and m.endswith("_best")
            }
            metric_target_best = list(metric_target_best.values())[0]

            metric_target_last = {
                m.replace("/metric", ""): v.detach().cpu().item()
                for m, v in metric.items()
                if m.startswith("metric/") and not m.endswith("_best")
            }
            metric_target_last = list(metric_target_last.values())[0]

            metric_rest = {
                m: v.detach().cpu().item() for m, v in metric.items() if m.startswith("metric_")
            }

            output = {
                "epoch": self.current_epoch,
                "step": self.global_step,
                "new_best": metric_target_best == metric_target_last,
                f"best_{self.metric_target}": metric_target_best,
                f"{self.metric_target}": metric_target_last,
            }

            for k, v in metric_rest.items():
                output[k] = v

            out_dir = Path(HydraConfig.get().runtime.output_dir) / "metric_log.jsonl"
            with out_dir.open("a", encoding="utf-8") as f:
                f.write(json.dumps(output, ensure_ascii=False) + "\n")
