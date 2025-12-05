import argparse

import hydra
from omegaconf import OmegaConf
from vidata import LayerConfigManager
from vidata.writers import SemSegWriter

from semantic_segmentation.eval import merge_with_ckpt
from semantic_segmentation.lightning_utils.logging import RankedLogger, set_lightning_logging
from semantic_segmentation.lightning_utils.prediction_writer import PredictionWriter
from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.targetmodule import TargetModule
from semantic_segmentation.modules.utils import build_datamodule, build_targetmodule

log = RankedLogger(__name__, rank_zero_only=True)
set_lightning_logging()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "-i", "--input", help="Path to the folder which contains the images to be predicted"
    )
    parser.add_argument("-o", "--output", help="Path to the Output folder")
    args, overrides = parser.parse_known_args()
    input_dir = args.input
    output_dir = args.output

    # --- Compose Hydra Config --- #
    hydra.initialize(config_path="../../config", version_base="1.3")
    cfg = hydra.compose(
        config_name="eval",
        overrides=overrides,
        return_hydra_config=True,
    )
    overrides = OmegaConf.from_dotlist(overrides)

    # Get the used checkpoint file
    assert cfg.ckpt_dir
    cfg, ckpt_file = merge_with_ckpt(cfg, cfg.ckpt_dir, cfg.get("ckpt_type", "best"), overrides)
    cfg.inference.Images.path = input_dir
    cfg.inference.Labels.path = output_dir

    datamodule: BaseDataModule = build_datamodule(cfg, ckpt_file)
    datamodule.setup("predict")
    predict_ds = datamodule.predict_dataloader()

    model: TargetModule = build_targetmodule(cfg, ckpt_file)

    lcm = LayerConfigManager(layer_config=cfg.inference.Labels, strict=False)
    fm = lcm.file_manager()
    data_wr = lcm.data_writer()
    tm = lcm.task_manager()
    pw = PredictionWriter(
        output_dir, file_manager=fm, label_writer=SemSegWriter(".png"), task_manager=tm
    )

    trainer = hydra.utils.instantiate(
        cfg.trainer, enable_progress_bar=cfg.settings.progressbar, callbacks=[pw], logger=[]
    )

    trainer.predict(model, predict_ds)
