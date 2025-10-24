from typing import Literal

import hydra
from omegaconf import DictConfig
from torch import Tensor
from torchmetrics import MaxMetric, Metric, MetricCollection, MinMetric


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
