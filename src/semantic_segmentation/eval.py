from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf, open_dict

from semantic_segmentation.lightning_utils.logging import RankedLogger, set_lightning_logging
from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.targetmodule import TargetModule
from semantic_segmentation.modules.utils import build_datamodule, build_targetmodule

log = RankedLogger(__name__, rank_zero_only=True)
set_lightning_logging()


def get_overrides():
    # Get the current overrides and parse as dict
    overrides_cl = list(hydra.core.hydra_config.HydraConfig.get().overrides.task)
    # Remove all + and ++ prefixes
    overrides_cl = [(x if not x.startswith("+") else x.replace("+", "", 1)) for x in overrides_cl]
    overrides_cl = [(x if not x.startswith("+") else x.replace("+", "", 1)) for x in overrides_cl]
    return OmegaConf.from_dotlist(overrides_cl)


@hydra.main(version_base=None, config_path="../../config", config_name="eval")
def evaluate(cfg):

    # Get the used checkpoint file
    assert cfg.ckpt_dir

    ckpt_file = list(
        Path(cfg.ckpt_dir).joinpath("checkpoints").glob(f"{cfg.get('ckpt_type','best')}_*")
    )
    if not ckpt_file:
        raise FileNotFoundError(f"No checkpoint file matching {cfg.get('ckpt_type','best')} found.")
    ckpt_file = ckpt_file[0]
    log.info(f"Loading checkpoint from {ckpt_file}")

    # Collect the config from the checkpoint
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    hparams = OmegaConf.create(ckpt["hyper_parameters"])
    datamodule_hparams = OmegaConf.create(ckpt["datamodule_hyper_parameters"])
    del ckpt

    # Collect the config from the commandline overrides
    overrides_cfg = get_overrides()

    # Merge the configs: 1) the run config 2) override with the config from the checkpoint 3) override the commandline arguments
    with open_dict(cfg):
        cfg = OmegaConf.merge(cfg, datamodule_hparams, hparams, overrides_cfg)

    # Initialize the datamodule and the model
    datamodule: BaseDataModule = build_datamodule(cfg, ckpt_file)
    model: TargetModule = build_targetmodule(cfg, ckpt_file)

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

    res = trainer.test(model=model, datamodule=datamodule)
    for k, v in res[0].items():
        log.info(f"{k}: {v}")


if __name__ == "__main__":
    evaluate()
