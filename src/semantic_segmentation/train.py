import hydra
import numpy as np
import torch
from hydra.utils import instantiate
from lightning import Callback
from lightning.pytorch.callbacks import LearningRateMonitor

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
    log.info(f"Output Directory:  {hydra.core.hydra_config.HydraConfig.get().runtime.output_dir}")

    # --- Logging Config, Torch and GPU information--- #
    log.info(f"Available GPUs: {torch.cuda.device_count()} - {torch.cuda.get_device_name()}")
    log.info(f"Selected GPUs: {cfg.trainer.devices}")
    log.info(f"CUDA version: {torch._C._cuda_getCompiledVersion()}")
    log.info(f"Pytorch version: {torch.__version__}")

    # --- Initialize the DataModule --- #
    datamodule = BaseDataModule(
        cfg.dataset,
        cfg.get("augmentation", {}),
        cfg.get("training", {}),
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
    )
    datamodule.setup("fit")

    # --- Number of Devices and Number of Steps --- #
    len_train = len(datamodule.train_dataset)
    num_samples_train = len(datamodule.train_dataset.image_file_manager)
    len_val = len(datamodule.val_dataset)
    num_samples_val = len(datamodule.val_dataset.image_file_manager)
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
    log.info(f"Training Dataset with length {len_train} and {num_samples_train} Samples")
    log.info(
        f"     Batch Size: {bs_train} | Devices: {num_devices} | Accumulate Grad Batches: {accumulate_grad_batches} | Effective BS: {effective_bs_train}"
    )
    log.info(
        f"     Steps per Epoch: {steps_epoch_train} | Epochs: {cfg.epochs} | Total Steps: {steps_global_train}"
    )

    log.info(f"Validation Dataset: {len_val} and {num_samples_val}")
    log.info(
        f"     Batch Size: {bs_val} | Devices: {num_devices} | Effective BS: {effective_bs_val}"
    )
    log.info(
        f"     Steps per Epoch: {steps_epoch_val} | Epochs: {cfg.epochs} | Total Steps: {steps_global_val}"
    )

    # --- Initialize the Model --- #
    model = TargetModule(
        model_cfg=cfg.model,
        optimizer_cfg=cfg.optimizer,
        scheduler_cfg=cfg.get("lr_scheduler", None),
        loss_cfg=cfg.loss,
        metric_cfg=cfg.metric,
        inference_cfg=cfg.get("inference", None),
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
        ckpt_path=cfg.get("ckpt_path"),
    )

    # --- Log Training Summary --- #
    log.info(f"Total Number of Training epochs: {trainer.current_epoch}")
    log.info(f"Total Number of Training steps: {trainer.global_step}")

    metric_dict = model.metric_val_best.compute()
    metric_name = [m.replace("metric/", "") for m in metric_dict][0]
    metric_val = [v.item() for v in metric_dict.values()][0]
    log.info(f"Best Validation Metric: {metric_name} = {metric_val}")

    # --- Run Test --- #
    if cfg.settings.get("test_after_fit", False):
        datamodule.setup("test")
        trainer.test(
            model,
            dataloaders=datamodule.test_dataloader(),
            ckpt_path="best" if cfg.settings.get("save_best", False) else None,
        )

        metric_dict = {
            k.replace("metric_test/", ""): v.item()
            for k, v in model.trainer.logged_metrics.items()
            if k.startswith("metric_test/")
        }
        for k, v in metric_dict.items():
            log.info(f"Test Metric: {k} = {v}")


if __name__ == "__main__":
    train()
