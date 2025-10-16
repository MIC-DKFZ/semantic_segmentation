# mypy: ignore-errors
import logging
from collections.abc import Mapping

import lightning as L
import torch
from lightning_utilities.core.rank_zero import rank_zero_only
from omegaconf import DictConfig, OmegaConf


@rank_zero_only
def log_hyperparameters(
    config: DictConfig,
    model: L.LightningModule,
    trainer: L.Trainer,
) -> None:
    hparams = OmegaConf.to_container(config)

    hparams["Info"] = {}
    hparams["Info"]["Parameter"] = sum(p.numel() for p in model.parameters())
    hparams["Info"]["trainable_Parameter"] = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    hparams["Info"]["Devices"] = trainer.num_devices

    for key in ["logger", "environment", "settings"]:
        hparams.pop(key, None)

    metric_name = f"{config.metric.target_metric}_{config.metric.target_interval}"
    for logger in trainer.loggers:
        # logger.log_hyperparams(hparams,metrics={f"metric/{metric_name}":float("nan"),f"metric/{metric_name}_best":float("nan")})
        logger.log_hyperparams(
            hparams,
            metrics={f"metric/{metric_name}": torch.inf, f"metric/{metric_name}_best": torch.inf},
        )


class RankedLogger(logging.LoggerAdapter):
    """A multi-GPU-friendly python command line logger.
    Taken from and credit to:
    https://github.com/ashleve/lightning-hydra-template/blob/main/src/utils/logging_utils.py
    """

    def __init__(
        self,
        name: str = __name__,
        rank_zero_only: bool = False,
        extra: Mapping[str, object] | None = None,
    ) -> None:
        """Initializes a multi-GPU-friendly python command line logger that logs on all processes
        with their rank prefixed in the log message.

        :param name: The name of the logger. Default is ``__name__``.
        :param rank_zero_only: Whether to force all logs to only occur on the rank zero process. Default is `False`.
        :param extra: (Optional) A dict-like object which provides contextual information. See `logging.LoggerAdapter`.
        """
        logger = logging.getLogger(name)
        super().__init__(logger=logger, extra=extra)
        self.rank_zero_only = rank_zero_only

    def log(self, level: int, msg: str, rank: int | None = None, *args, **kwargs) -> None:
        """Delegate a log call to the underlying logger, after prefixing its message with the rank
        of the process it's being logged from. If `'rank'` is provided, then the log will only
        occur on that rank/process.

        :param level: The level to log at. Look at `logging.__init__.py` for more information.
        :param msg: The message to log.
        :param rank: The rank to log at.
        :param args: Additional args to pass to the underlying logging function.
        :param kwargs: Any additional keyword args to pass to the underlying logging function.
        """
        if self.isEnabledFor(level):
            msg, kwargs = self.process(msg, kwargs)
            current_rank = getattr(rank_zero_only, "rank", None)
            if current_rank is None:
                raise RuntimeError("The `rank_zero_only.rank` needs to be set before use")
            if self.rank_zero_only:
                if current_rank == 0:
                    self.logger.log(level, msg, *args, **kwargs)
            else:
                if rank is None or current_rank == rank:
                    self.logger.log(level, msg, *args, **kwargs)


def set_lightning_logging():
    """Removes all handlers from PyTorch Lightning loggers to avoid conflicts with Hydra's logging
    system.

    This function iterates through all loggers registered in the logging system, identifies those
    related to PyTorch Lightning by checking their name, and removes their handlers to prevent
    double logging of messages.
    """
    all_loggers = logging.Logger.manager.loggerDict

    # Filter out the loggers that are not instances of logging.Logger
    active_loggers = [
        logger for logger in all_loggers.values() if isinstance(logger, logging.Logger)
    ]

    # Check if logger is connected to lightning, if true remove the data_handler
    for logger in active_loggers:
        if logger.handlers != [] and "lightning" in logger.name:
            logger.removeHandler(logger.handlers[0])
            logger.setLevel(logging.INFO)
