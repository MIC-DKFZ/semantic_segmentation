from pathlib import Path

import hydra
from lightning import Trainer
from torch.utils.data import DataLoader, Dataset
from vidata import LayerConfigManager

from semantic_segmentation.eval import get_overrides, merge_with_ckpt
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
    if not cfg.input.path:
        raise ValueError("Input path is required. Set `input.path=<path>`.")
    if not cfg.output.path:
        raise ValueError("Output path is required. Set `output.path=<path>`.")

    log.info(f"Input Directory:   {cfg.input.path}")
    log.info(f"Output Directory:  {cfg.output.path}")
    log.info(f"Checkpoint Dir:    {cfg.ckpt_dir}")

    overrides_cfg = get_overrides()

    cfg, ckpt_file = merge_with_ckpt(
        cfg, cfg.ckpt_dir, cfg.inference.get("ckpt_type", "best"), overrides_cfg
    )
    log.info(f"Checkpoint File:   {Path(ckpt_file).name}")

    # # Initialize the datamodule and the model
    datamodule: BaseDataModule = build_datamodule(cfg, ckpt_file)
    datamodule.setup("predict")
    predict_ds = datamodule.predict_dataloader()
    if isinstance(predict_ds, Dataset):
        log.info(f"Files to Predict:  {len(predict_ds.image_file_manager)}")
    elif isinstance(predict_ds, DataLoader):
        log.info(f"Files to Predict:  {len(predict_ds.dataset.image_file_manager)}")
    else:
        raise ValueError(f"Unsupported Data Loader: {type(predict_ds)}")
    log.info(f"Prediction Steps:  {len(predict_ds)}")
    model: TargetModule = build_targetmodule(cfg, ckpt_file)

    lout_cm = LayerConfigManager(layer_config=cfg.inference.output, strict=False)
    lout_fm = lout_cm.file_manager()
    lout_wr = lout_cm.data_writer()
    lout_tm = lout_cm.task_manager()
    lout_pw = PredictionWriter(file_manager=lout_fm, label_writer=lout_wr, task_manager=lout_tm)
    trainer = Trainer(
        **cfg.trainer,
        callbacks=[lout_pw],
        logger=[],
    )
    trainer.predict(model=model, dataloaders=predict_ds)


if __name__ == "__main__":
    predict()
