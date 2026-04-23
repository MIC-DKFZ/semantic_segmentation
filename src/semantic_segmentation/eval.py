from pathlib import Path

import hydra
import torch
from hydra.errors import ConfigCompositionException
from hydra.utils import instantiate
from omegaconf import OmegaConf

from semantic_segmentation.lightning_utils.logging import RankedLogger, set_lightning_logging
from semantic_segmentation.modules.datamodule import BaseDataModule
from semantic_segmentation.modules.targetmodule import TargetModule
from semantic_segmentation.modules.utils import build_datamodule, build_targetmodule

log = RankedLogger(__name__, rank_zero_only=True)
set_lightning_logging()

_MISSING = object()


def get_ckpt_file(ckpt_dir, ckpt_type="last"):
    ckpt_files = list(Path(ckpt_dir).joinpath("checkpoints").glob("*.ckpt"))
    if len(ckpt_files) == 0:
        raise FileNotFoundError("No checkpoint file found.")

    if ckpt_type is not None:
        ckpt_files = [file for file in ckpt_files if file.name.startswith(ckpt_type)]

        if len(ckpt_files) != 1:
            raise RuntimeError(
                f"Expected exactly one checkpoint file for '{ckpt_type}', found {len(ckpt_files)}: "
                f"{[str(p) for p in ckpt_files]}"
            )
    return ckpt_files[0]


def _normalize_cli(ov: str) -> str:
    if ov.startswith("++"):
        return ov[2:]
    if ov.startswith("+"):
        return ov[1:]
    return ov


@hydra.main(version_base=None, config_path="../../config", config_name="eval")
def evaluate(cfg):
    if not cfg.ckpt_dir:
        raise ValueError("Checkpoint directory is required. Set `ckpt_dir=<path>`.")
    output_dir = Path(hydra.core.hydra_config.HydraConfig.get().runtime.output_dir)

    log.info(f"Output Directory:  {output_dir}")
    log.info(f"Experiment ID:     {output_dir.parent.parent.name}")
    log.info(f"Run ID:            {output_dir.parent.name}")
    log.info(f"Eval ID:           {output_dir.name}")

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

        cfg_eval = hydra.compose(config_name="eval", overrides=overrides_ckpt + overrides_cl)
    except ConfigCompositionException as e:
        log.warning(f"compose(eval) failed, fallback to checkpoint config: {e}")
        cfg_eval = cfg_ckpt

    ckpt_file = get_ckpt_file(ckpt_dir, cfg_eval.inference.get("ckpt_type", "last"))
    datamodule: BaseDataModule = build_datamodule(cfg_eval, ckpt_file)
    model: TargetModule = build_targetmodule(cfg_eval, ckpt_file)

    if cfg_eval.settings.compile:
        model = torch.compile(model)

    # --- Initialize the Logger --- #
    logger = instantiate(cfg_eval.logger)

    # --- Initialize the Trainer --- #
    trainer = hydra.utils.instantiate(
        cfg_eval.trainer,
        enable_progress_bar=cfg_eval.settings.progressbar,
        logger=logger,
    )

    res = trainer.test(model=model, datamodule=datamodule)
    for k, v in res[0].items():
        log.info(f"{k}: {v}")


if __name__ == "__main__":
    evaluate()
