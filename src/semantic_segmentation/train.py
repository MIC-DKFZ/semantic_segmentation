import shutil
from pathlib import Path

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
from semantic_segmentation.modules.utils import build_datamodule, build_targetmodule
from semantic_segmentation.utils.hydra_resolver import uid

log = RankedLogger(__name__, rank_zero_only=True)
set_lightning_logging()


@hydra.main(version_base=None, config_path="../../config", config_name="train")
def train(cfg):

    output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
    # --- Logging and Path information--- #
    log.info(f"Output Directory:  {output_dir}")
    log.info(f"Dataset Name:      {cfg.dataset.name}")
    log.info(f"Model Name:        {cfg.model.name}")
    log.info(f"Experiment ID:     {output_dir.parent.name}")
    log.info(f"Run ID:            {output_dir.name}")

    # --- Torch and GPU information--- #
    num_devices = torch.cuda.device_count() if cfg.trainer.devices == -1 else cfg.trainer.devices
    if torch.cuda.is_available():
        log.info(f"Available GPUs:    {torch.cuda.device_count()} - {torch.cuda.get_device_name()}")
        log.info(f"Selected GPUs:     {num_devices}")
        log.info(f"CUDA version:      {torch.version.cuda}")
        log.info(f"Pytorch version:   {torch.__version__}")

    # --- Initialize the DataModule --- #
    accumulate_grad_batches = cfg.trainer.get("accumulate_grad_batches", 1)
    datamodule: BaseDataModule = build_datamodule(
        cfg, num_devices=num_devices, accumulate_grad_batches=accumulate_grad_batches
    )
    datamodule.setup("fit")

    # --- Compute and Log the Data Related Training Properties --- #
    # Train Data
    len_train = len(datamodule.train_dataset)
    num_samples_train = len(datamodule.train_dataset.image_file_manager)
    bs_train = datamodule.effective_batch_size("train")
    bs_train_dl = datamodule.dataloader_batch_size("train")
    steps_epoch_train = int(len_train // bs_train)
    steps_global_train = steps_epoch_train * cfg.epochs

    log.info(f"Training Dataset with length {len_train} and {num_samples_train} Samples")
    log.info(f"     Batch Size: {bs_train} | Devices: {num_devices} | Accumulate Grad Batches: {accumulate_grad_batches} | Dataloader Batch Size: {bs_train_dl}")  # fmt: skip
    log.info(f"     Steps per Epoch: {steps_epoch_train} | Epochs: {cfg.epochs} | Total Steps: {steps_global_train}")  # fmt: skip

    # Validation Data
    len_val = len(datamodule.val_dataset)
    num_samples_val = len(datamodule.val_dataset.image_file_manager)
    bs_val = datamodule.effective_batch_size("val")
    bs_val_dl = datamodule.dataloader_batch_size("val")
    steps_epoch_val = int(np.ceil(len_val / bs_val))
    steps_global_val = steps_epoch_val * cfg.epochs

    log.info(f"Validation Dataset with length {len_val} and {num_samples_val} Samples")
    log.info(f"     Batch Size: {bs_val} | Devices: {num_devices} | Dataloader Batch Size: {bs_val_dl}" )  # fmt: skip
    log.info(f"     Steps per Epoch: {steps_epoch_val} | Epochs: {cfg.epochs} | Total Steps: {steps_global_val}")  # fmt: skip

    # Write some needed stuff to config
    cfg.num_devices = num_devices
    cfg.steps = steps_global_train
    cfg.effective_batch_size = bs_train

    # --- Initialize the Model --- #
    model: TargetModule = build_targetmodule(cfg)
    if cfg.settings.compile:
        model = torch.compile(model)

    # --- Initialize Callbacks --- #
    callbacks: list[Callback] = [LearningRateMonitor(logging_interval="step")]
    if cfg.settings.save_best or cfg.settings.save_last:
        metric_key = f"{cfg.metric.target_metric}_{cfg.metric.target_interval}"
        callbacks.append(
            ReducedModelCheckpoint(
                save_top_k=1 if cfg.settings.save_best else 0,
                save_last=cfg.settings.save_last,
                monitor=f"metric/{metric_key}",
                filename=f"best_epoch{{epoch:03d}}_{metric_key}_{{metric/{metric_key}:.3f}}",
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
        datamodule=datamodule,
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

        cfg.logger.save_dir = output_dir / f"eval_{uid()}"
        shutil.copytree(output_dir / ".hydra", Path(cfg.logger.save_dir) / ".hydra")
        logger = instantiate(cfg.logger)
        trainer.logger = logger

        # Test Data
        len_test = len(datamodule.test_dataset)
        bs_test = datamodule.effective_batch_size("test")
        bs_test_dl = datamodule.dataloader_batch_size("test")
        steps_test = int(np.ceil(len_test / bs_test))

        log.info(f"Test Dataset with length {len_test}")
        log.info(f"     Batch Size: {bs_test} | Devices: {num_devices} | Dataloader Batch Size: {bs_test_dl}")  # fmt: skip
        log.info(f"     Total Steps: {steps_test}")  # fmt: skip

        use_best = cfg.inference.get("ckpt_type", "best") == "best" and cfg.settings.get(
            "save_best", False
        )
        ckpt_type = "best" if use_best else "last"
        log.info(f"     Checkpoint Type: {ckpt_type}")
        trainer.test(
            model,
            dataloaders=datamodule.test_dataloader(),
            ckpt_path="best" if use_best else None,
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
