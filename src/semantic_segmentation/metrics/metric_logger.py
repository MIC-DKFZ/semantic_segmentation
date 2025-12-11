import json
from pathlib import Path

from lightning import LightningModule
from torch import Tensor
from torchmetrics import Metric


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

            # out_dir = Path(HydraConfig.get().runtime.output_dir) / f"{file_name}.jsonl"
            out_dir = Path(self.lightning_module.trainer.logger.save_dir) / f"{file_name}.jsonl"
            with out_dir.open("a", encoding="utf-8") as f:
                f.write(json.dumps(output, ensure_ascii=False) + "\n")
