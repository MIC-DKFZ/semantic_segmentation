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


def merge_with_ckpt(cfg, ckpt_dir, ckpt_type, overrides, verbose=False):

    ckpt_file = list(Path(ckpt_dir).joinpath("checkpoints").glob(f"{ckpt_type}_*"))
    if len(ckpt_file) == 0:
        raise FileNotFoundError("No checkpoint file found.")
    elif len(ckpt_file) > 1:
        raise RuntimeError(
            f"Expected exactly one checkpoint file for '{ckpt_type}', found {len(ckpt_file)}: "
            f"{[str(p) for p in ckpt_file]}"
        )
    ckpt_file = ckpt_file[0]
    if verbose:
        log.info(f"Loading checkpoint from {ckpt_file}")

    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    hparams = OmegaConf.create(ckpt["hyper_parameters"])
    datamodule_hparams = OmegaConf.create(ckpt["datamodule_hyper_parameters"])
    del ckpt
    with open_dict(cfg):
        cfg = OmegaConf.merge(cfg, datamodule_hparams, hparams, overrides)
    return cfg, ckpt_file


@hydra.main(version_base=None, config_path="../../config", config_name="eval")
def evaluate(cfg):
    # Get the used checkpoint file
    if not cfg.ckpt_dir:
        raise ValueError("Checkpoint directory is required. Set `ckpt_dir=<path>`.")
    output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)
    log.info(f"Output Directory:  {output_dir}")
    log.info(f"Experient ID:      {output_dir.parent.parent.name}")
    log.info(f"Run ID:            {output_dir.parent.name}")
    log.info(f"Eval ID:           {output_dir.name}")

    overrides_cfg = get_overrides()
    cfg, ckpt_file = merge_with_ckpt(
        cfg, cfg.ckpt_dir, cfg.inference.get("ckpt_type", "best"), overrides_cfg
    )
    log.info(f"Checkpoint File:   {Path(ckpt_file).name}")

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
