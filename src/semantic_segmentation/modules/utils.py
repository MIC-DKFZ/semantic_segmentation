from pathlib import Path

from omegaconf import DictConfig

from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.targetmodule import TargetModule


def build_datamodule(
    cfg: DictConfig,
    ckpt_path: Path | str | None = None,
    num_devices: int = 1,
    accumulate_grad_batches: int = 1,
) -> BaseDataModule:
    if ckpt_path is None:
        datamodule = BaseDataModule(
            dataset=cfg.dataset,
            augmentation=cfg.augmentation,
            training=cfg.training,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            inference=cfg.inference,
        )
    else:
        datamodule = BaseDataModule.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            dataset=cfg.dataset,
            augmentation=cfg.augmentation,
            training=cfg.training,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            inference=cfg.inference,
        )
    datamodule.set_num_devices(num_devices)
    datamodule.set_accumulate_grad_batches(accumulate_grad_batches)

    return datamodule


def build_targetmodule(cfg: DictConfig, ckpt_path: Path | str | None = None) -> TargetModule:
    if ckpt_path is None:
        targetmodule = TargetModule(
            model=cfg.model,
            optimizer=cfg.optimizer,
            lr_scheduler=cfg.get("lr_scheduler", None),
            loss=cfg.loss,
            metric=cfg.metric,
            inference=cfg.inference,
        )
    else:
        targetmodule = TargetModule.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            model=cfg.model,
            optimizer=cfg.optimizer,
            lr_scheduler=cfg.get("lr_scheduler", None),
            loss=cfg.loss,
            metric=cfg.metric,
            inference=cfg.inference,
        )
    return targetmodule
