from pathlib import Path

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.utils import instantiate

from semantic_segmentation.lightning_utils.logging import RankedLogger, set_lightning_logging
from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.targetmodule import TargetModule

log = RankedLogger(__name__, rank_zero_only=True)
set_lightning_logging()


@hydra.main(version_base=None, config_path="../../config", config_name="eval")
def evaluate(cfg):
    hydra_cfg = HydraConfig.get()

    # Get the hydra config groups, excluding the hydra ones
    config_groups = hydra_cfg.runtime.choices.keys()
    config_groups = [cg for cg in config_groups if not cg.startswith("hydra")]

    # Get the current overrides and parse as dict
    overrides_cl = hydra.core.hydra_config.HydraConfig.get().overrides.task
    parsed = OverridesParser.create().parse_overrides(overrides_cl)
    overrides_dict = {x.key_or_group: x.value() for x in parsed}

    # Explicitly set the complete config for the override config groups
    override_cg = [k for k in overrides_dict if k in config_groups]
    for cg in override_cg:
        overrides_dict[cg] = cfg[cg]

    # Get the used checkpoint file
    assert cfg.ckpt_dir
    ckpt_file = list(
        Path(cfg.ckpt_dir).joinpath("checkpoints").glob(f"{cfg.get('ckpt_type','best')}_*")
    )
    if not ckpt_file:
        raise FileNotFoundError(f"No checkpoint file matching {cfg.get('ckpt_type','best')} found.")
    ckpt_file = ckpt_file[0]
    log.info(f"Loading checkpoint from {ckpt_file}")

    # Initialize the datamodule and the model
    datamodule = BaseDataModule.load_from_checkpoint(
        checkpoint_path=ckpt_file, **overrides_dict
    )  # ,dataset=cfg.dataset)#**overrides_dict)
    model = TargetModule.load_from_checkpoint(checkpoint_path=ckpt_file, **overrides_dict)

    if cfg.settings.compile:
        model = torch.compile(model)

    # --- Initialize the Logger --- #
    logger = instantiate(cfg.logger)

    # --- Initialize the Trainer --- #
    trainer = hydra.utils.instantiate(
        cfg.trainer,
        enable_progress_bar=cfg.settings.progressbar,
        logger=logger,
    )

    res = trainer.test(model=model, datamodule=datamodule)  # , ckpt_path=ckpt_file)
    for k, v in res[0].items():
        log.info(f"{k}: {v}")


if __name__ == "__main__":
    evaluate()
