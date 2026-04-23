from pathlib import Path

import hydra
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from vidata import LayerConfigManager

from semantic_segmentation.eval import _MISSING, _normalize_cli, get_ckpt_file
from semantic_segmentation.lightning_utils.logging import RankedLogger, set_lightning_logging
from semantic_segmentation.lightning_utils.prediction_writer import PredictionWriter
from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.targetmodule import TargetModule
from semantic_segmentation.modules.utils import build_datamodule, build_targetmodule

log = RankedLogger(__name__, rank_zero_only=True)
set_lightning_logging()


@hydra.main(version_base=None, config_path="../../config", config_name="predict")
def predict(cfg):
    if not cfg.ckpt_dir:
        raise ValueError("Checkpoint directory is required. Set `ckpt_dir=<path>`.")
    if not cfg.input_dir:
        raise ValueError("Input path is required. Set `input_dir=<path>`.")
    if not cfg.output_dir:
        raise ValueError("Output path is required. Set `output_dir=<path>`.")

    log.info(f"Input Directory:   {cfg.input_dir}")
    log.info(f"Output Directory:  {cfg.output_dir}")
    log.info(f"Checkpoint Dir:    {cfg.ckpt_dir}")
    ckpt_dir = cfg.ckpt_dir

    cfg_ckpt = OmegaConf.load(Path(ckpt_dir) / ".hydra" / "config.yaml")

    overrides_cl = list(hydra.core.hydra_config.HydraConfig.get().overrides.task)
    overrides_cl = [ov for ov in overrides_cl if not ov.startswith("ckpt_dir=")]
    overrides_cl = [_normalize_cli(ov) for ov in overrides_cl]
    overrides_cl = [
        ov if OmegaConf.select(cfg_ckpt, ov.split("=", 1)[0], default=_MISSING) else f"++{ov}"
        for ov in overrides_cl
    ]

    overrides_ckpt = OmegaConf.load(Path(ckpt_dir) / ".hydra" / "overrides.yaml")
    overrides_ckpt = [ov for ov in overrides_ckpt if not ov.startswith("environment")]
    try:

        cfg_pred = hydra.compose(config_name="predict", overrides=overrides_ckpt + overrides_cl)
    except ConfigCompositionException as e:
        log.warning(f"compose(eval) failed, fallback to checkpoint config: {e}")
        cfg_pred = cfg_ckpt

    ckpt_file = get_ckpt_file(ckpt_dir, cfg_pred.inference.get("ckpt_type", "last"))
    datamodule: BaseDataModule = build_datamodule(cfg_pred, ckpt_file)
    model: TargetModule = build_targetmodule(cfg_pred, ckpt_file)

    datamodule.setup("predict")
    predict_ds = datamodule.predict_dataloader()
    if isinstance(predict_ds, Dataset):
        log.info(f"Files to Predict:  {len(predict_ds.image_file_manager)}")
    elif isinstance(predict_ds, DataLoader):
        log.info(f"Files to Predict:  {len(predict_ds.dataset.image_file_manager)}")
    else:
        raise ValueError(f"Unsupported Data Loader: {type(predict_ds)}")

    lout_cm = LayerConfigManager(layer_config=cfg_pred.inference.output, strict=False)
    lout_fm = lout_cm.file_manager()
    lout_wr = lout_cm.data_writer()
    lout_tm = lout_cm.task_manager()
    lout_pw = PredictionWriter(file_manager=lout_fm, label_writer=lout_wr, task_manager=lout_tm)

    trainer = hydra.utils.instantiate(
        cfg_pred.trainer,
        callbacks=[lout_pw],
        logger=[],
    )

    trainer.predict(model=model, dataloaders=predict_ds)


if __name__ == "__main__":
    predict()
