from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.targetmodule import TargetModule


def _resolved(node):
    if isinstance(node, DictConfig):
        return OmegaConf.create(OmegaConf.to_container(node, resolve=True))
    else:
        return node


def build_datamodule(
    cfg: DictConfig,
    ckpt_path: Path | str | None = None,
    num_devices: int = 1,
    accumulate_grad_batches: int = 1,
) -> BaseDataModule:
    if ckpt_path is None:
        datamodule = BaseDataModule(
            dataset=_resolved(cfg.dataset),
            augmentation=_resolved(cfg.augmentation),
            training=_resolved(cfg.training),
            batch_size=_resolved(cfg.batch_size),
            num_workers=_resolved(cfg.num_workers),
            inference=_resolved(cfg.inference),
        )
    else:
        datamodule = BaseDataModule.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            dataset=_resolved(cfg.dataset),
            augmentation=_resolved(cfg.augmentation),
            training=_resolved(cfg.training),
            batch_size=_resolved(cfg.batch_size),
            num_workers=_resolved(cfg.num_workers),
            inference=_resolved(cfg.inference),
        )
    datamodule.set_num_devices(num_devices)
    datamodule.set_accumulate_grad_batches(accumulate_grad_batches)

    return datamodule


def build_targetmodule(cfg: DictConfig, ckpt_path: Path | str | None = None) -> TargetModule:
    if ckpt_path is None:
        targetmodule = TargetModule(
            model=_resolved(cfg.model),
            optimizer=_resolved(cfg.optimizer),
            lr_scheduler=_resolved(cfg.get("lr_scheduler", None)),
            loss=_resolved(cfg.loss),
            metric=_resolved(cfg.metric),
            inference=_resolved(cfg.inference),
            # num_classes=_resolved(cfg.num_classes),
            # pretrained=_resolved(cfg.pretrained),
            # ignore_bg=_resolved(cfg.ignore_bg),
            # ignore_index=_resolved(cfg.ignore_index),
        )
    else:
        # if "pretrained" in cfg:
        if "pretrained" in cfg.model:
            cfg.model.pretrained = None
        targetmodule = TargetModule.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            model=_resolved(cfg.model),
            optimizer=_resolved(cfg.optimizer),
            lr_scheduler=_resolved(cfg.get("lr_scheduler", None)),
            loss=_resolved(cfg.loss),
            metric=_resolved(cfg.metric),
            inference=_resolved(cfg.inference),
            # num_classes=_resolved(cfg.num_classes),
            # pretrained=_resolved(cfg.pretrained),
            # ignore_bg=_resolved(cfg.ignore_bg),
            # ignore_index=_resolved(cfg.ignore_index),
        )
    return targetmodule
