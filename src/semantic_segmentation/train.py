import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from lightning import Callback
from lightning.pytorch.callbacks import LearningRateMonitor
from omegaconf import OmegaConf

from semantic_segmentation.lightning_utils.checkpointing import ReducedModelCheckpoint
from semantic_segmentation.lightning_utils.logging import (
    RankedLogger,
    log_hyperparameters,
    set_lightning_logging,
)
from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.targetmodule import TargetModule

log = RankedLogger(__name__, rank_zero_only=True)
set_lightning_logging()


@hydra.main(version_base=None, config_path="../../config", config_name="train")
def train(cfg):
    # --- Logging Config, Torch and GPU information--- #
    log.info(OmegaConf.to_yaml(cfg, resolve=True))
    log.info(f"Available GPUs: {torch.cuda.device_count()} - {torch.cuda.get_device_name()}")
    log.info(f"Selected GPUs: {cfg.trainer.devices}")
    log.info(f"CUDA version: {torch._C._cuda_getCompiledVersion()}")
    log.info(f"Pytorch version: {torch.__version__}")

    # --- Initialize the DataModule --- #
    datamodule = BaseDataModule(
        cfg.dataset,
        cfg.get("augmentation", {}),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    datamodule.setup("fit")

    # --- Number of Devices and Number of Steps --- #
    len_train = len(datamodule.train_dataset)
    len_val = len(datamodule.val_dataset)
    bs_train = datamodule.batch_size_train
    bs_val = datamodule.batch_size_val
    accumulate_grad_batches = cfg.trainer.get("accumulate_grad_batches", 1)
    num_devices = torch.cuda.device_count() if cfg.trainer.devices == -1 else cfg.trainer.devices

    effective_bs_train = bs_train * num_devices * accumulate_grad_batches
    steps_epoch_train = int(
        np.ceil(len_train // (bs_train * num_devices) / accumulate_grad_batches)
    )
    steps_global_train = steps_epoch_train * cfg.epochs

    effective_bs_val = bs_val * num_devices
    steps_epoch_val = int(np.ceil(len_val / effective_bs_val))
    steps_global_val = steps_epoch_val * cfg.epochs

    cfg.num_devices = num_devices
    cfg.steps = steps_global_train
    cfg.effective_batch_size = effective_bs_train

    # Training: BS 32 - Devices 3 - ACCGB 7 --> effective BS 672
    # Training: Len 9991 - effBS 672 --> steps 14 - total 28
    # Number of steps: 30

    log.info(
        f"Training: BS {bs_train} - Devices {num_devices} - ACCGB {accumulate_grad_batches} --> effective BS {effective_bs_train}"
    )
    log.info(
        f"Training: Len {len_train} - effBS {effective_bs_train} --> steps {steps_epoch_train} - total {steps_global_train}"
    )

    log.info(f"Validation: BS {bs_val} - Devices {num_devices} --> effective BS {effective_bs_val}")
    log.info(
        f"Validation: Len {len_val} - effBS {effective_bs_val} --> steps {steps_epoch_val} - total {steps_global_val} "
    )

    # --- Initialize the Model --- #
    model = TargetModule(
        model_cfg=cfg.model,
        optimizer_cfg=cfg.optimizer,
        scheduler_cfg=cfg.get("lr_scheduler", None),
        loss_cfg=cfg.loss,
        metric_cfg=cfg.metric,
    )
    if cfg.settings.compile:
        model = torch.compile(model)

    # --- Initialize Callbacks --- #
    callbacks: list[Callback] = [LearningRateMonitor(logging_interval="step")]
    if cfg.settings.save_best or cfg.settings.save_last:
        metric_key = cfg.metric.target_metric
        callbacks.append(
            ReducedModelCheckpoint(
                save_top_k=1 if cfg.settings.save_best else 0,
                save_last=cfg.settings.save_last,
                monitor=f"metric/{metric_key}",
                filename=f"best_epoch{{epoch:03d}}_{metric_key}_{{metric/{metric_key}:.2f}}",
                reduce_after_fit=cfg.settings.reduce_after_fit,
                mode=cfg.metric.mode,
                auto_insert_metric_name=False,
            )
        )

    # --- Initialize the Logger --- #
    logger = instantiate(cfg.logger)

    # --- Initialize the Trainer --- #
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        enable_progress_bar=cfg.settings.progressbar,
        enable_checkpointing=cfg.settings.save_best or cfg.settings.save_last,
        callbacks=callbacks,
        logger=logger,
        strategy="ddp" if num_devices > 1 else "auto",
        sync_batchnorm=num_devices > 1,
    )
    # --- Log Hyperparameters --- #
    log_hyperparameters(cfg, model, trainer)

    # --- Start Training --- #
    trainer.fit(
        model,
        train_dataloaders=datamodule.train_dataloader(),
        val_dataloaders=datamodule.val_dataloader(),
        ckpt_path=cfg.paths.get("ckpt_path"),
    )
    log.info(f"Number of steps: {trainer.global_step}")
    if cfg.settings.get("test_after_fit", False):
        datamodule.setup("test")
        trainer.test(
            model,
            dataloaders=datamodule.test_dataloader(),
            ckpt_path="best" if cfg.settings.get("save_best", False) else None,
        )


if __name__ == "__main__":
    train()
