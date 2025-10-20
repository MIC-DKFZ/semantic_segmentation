import json
from pathlib import Path
from typing import Literal

import hydra
from hydra.core.hydra_config import HydraConfig
from lightning import LightningModule
from omegaconf import DictConfig
from torch import Tensor
from torchmetrics import MaxMetric, Metric, MetricCollection, MinMetric


class MetricTracker(Metric):
    """Wrapper around Metric to track a target metric from a dict."""

    def __init__(self, target_metric: str | None = None, name: str | None = None) -> None:
        super().__init__()
        self.target_metric = target_metric
        self.name = name

    def update(self, value: Tensor | dict[str, Tensor]) -> None:
        """Update the metric state with the value of the target metric."""
        if isinstance(value, dict) and self.target_metric is not None:
            if self.target_metric not in value:
                raise KeyError(
                    f"Key '{self.target_metric}' not found in the dict passed to MetricTracker"
                )
            value = value[self.target_metric]
        super().update(value)

    def compute(self) -> Tensor | dict[str, Tensor]:
        """Compute and return the tracked metric.

        Returns:
            Tensor or dict[str, Tensor]: If `name` is specified, returns a dictionary
            with `name` as the key; otherwise, returns the raw tensor.
        """
        res = super().compute()
        if self.name is not None:
            res = {self.name: res}
        return res


class MetricMaxTracker(MetricTracker, MaxMetric):
    """Tracks the maximum value of a target metric over multiple updates.

    Inherits from `MetricTracker` and `torchmetrics.MaxMetric`.
    """


class MetricMinTracker(MetricTracker, MinMetric):
    """Tracks the minimum value of a target metric over multiple updates.

    Inherits from `MetricTracker` and `torchmetrics.MinMetric`.
    """


def get_metric_tracker(
    target_metric: str, name: str, mode: Literal["min", "max"] = "min"
) -> MetricTracker:
    """Factory function to create a metric tracker for monitoring a target metric.
    Depending on the `mode`, it will return a tracker that keeps track of
    either the minimum or maximum value of the metric over time.
    """
    if mode == "min":
        metric_cls = MetricMinTracker
    elif mode == "max":
        metric_cls = MetricMaxTracker
    else:
        raise NotImplementedError(f"Metric Mode {mode} not implemented.")

    return metric_cls(
        target_metric=target_metric,
        name=name,
    )


class MetricModule(MetricCollection):
    """Collection of metrics instantiated from Hydra config."""

    def __init__(self, cfg: DictConfig, **kwargs):
        """
        Args:
            cfg (DictConfig): Dictionary of metric configurations (Hydra style).
            **kwargs: Forwarded to MetricCollection constructor.
        """
        metrics = {
            name: hydra.utils.instantiate(metric_cfg)
            for name, metric_cfg in cfg.items()
            if isinstance(metric_cfg, DictConfig) and "_target_" in metric_cfg
        }
        super().__init__(metrics, **kwargs)


class MetricLogger:
    """Logs metrics to both LightningModule and a JSONL file.

    Args:
        lightning_module (LightningModule): Lightning module to log metrics to.
        target_metric_name (str): Name of the main metric to track.
        target_interval (str, optional): Logging interval, either "step" or "epoch". Defaults to "step".
    """

    def __init__(
        self,
        lightning_module: LightningModule,
        target_metric_name: str,
        target_interval: str = "step",
    ):
        self.lightning_module = lightning_module
        self.target_metric_name = target_metric_name
        self.target_interval = target_interval

    def get_target_name(self, stage: str | None = None) -> str:
        """Return fully qualified metric name with stage and interval prefix."""
        prefix = f"metric_{stage}/" if stage is not None else "metric/"
        return f"{prefix}{self.target_metric_name}_{self.target_interval}"

    def log_metric(self, results: dict[str, Tensor], postfix: str = "", *args, **kwargs) -> None:
        """Log a batch or epoch metric to the LightningModule.

        Handles both single-value tensors and batched values.

        Args:
            results (dict[str, Tensor]): Dictionary of metric name -> value.
            postfix (str, optional): Postfix to append to metric names.
        """
        if not self.lightning_module.trainer.sanity_checking:
            for name, value in results.items():
                if isinstance(value, list) or value.ndim > 0:
                    for i, v in enumerate(value):
                        self.lightning_module.log_epoch(
                            f"{name}{i}{postfix}",
                            v.float(),
                            *args,
                            **kwargs,
                        )
                else:

                    self.lightning_module.log_epoch(
                        f"{name}{postfix}",
                        value.float(),
                        *args,
                        **kwargs,
                    )

    def log_best_metric(self, results: dict[str, Tensor], metric_best: Metric) -> None:
        """Compute and log current and best metrics to the LightningModule.

        Args:
            results (dict[str, Tensor]): Dictionary of metric values.
            metric_best (MinMetric | MaxMetric): Tracker for best metric computation.
        """
        if not self.lightning_module.trainer.sanity_checking:

            current = metric_best(results)
            best = metric_best.compute()
            best = {f"{k}_best": v for k, v in best.items()}

            self.lightning_module.log_dict(
                current,
                prog_bar=True,
                rank_zero_only=True,
                logger=True,
                sync_dist=self.lightning_module.trainer.num_devices > 1,
            )
            self.lightning_module.log_dict(
                best,
                prog_bar=True,
                rank_zero_only=True,
                logger=True,
                sync_dist=self.lightning_module.trainer.num_devices > 1,
            )

    def log_to_file(self, results: dict[str, Tensor], file_name: str = "metric_log") -> None:
        """Log metrics to a JSONL file.

        Args:
            results (dict[str, Tensor]): Dictionary of metric values.
            file_name (str, optional): Base name of the output JSONL file.
        """
        if not self.lightning_module.trainer.sanity_checking:
            metric_target_best = {
                m.replace("/metric", ""): v.detach().cpu().item()
                for m, v in results.items()
                if m.startswith("metric/") and m.endswith("_best")
            }
            metric_target_best = list(metric_target_best.values())[0]

            metric_target_last = {
                m.replace("/metric", ""): v.detach().cpu().item()
                for m, v in results.items()
                if m.startswith("metric/") and not m.endswith("_best")
            }
            metric_target_last = list(metric_target_last.values())[0]

            metric_rest = {
                m: v.detach().cpu().item() for m, v in results.items() if m.startswith("metric_")
            }

            output = {
                "epoch": self.lightning_module.current_epoch,
                "step": self.lightning_module.global_step,
                "new_best": metric_target_best == metric_target_last,
                f"best_{self.target_metric_name}": metric_target_best,
                f"{self.target_metric_name}": metric_target_last,
            }

            for k, v in metric_rest.items():
                output[k] = v

            out_dir = Path(HydraConfig.get().runtime.output_dir) / f"{file_name}.jsonl"
            with out_dir.open("a", encoding="utf-8") as f:
                f.write(json.dumps(output, ensure_ascii=False) + "\n")
