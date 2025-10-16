import os

import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import ModelCheckpoint
from pytorch_lightning.utilities.rank_zero import rank_zero_only


class ReducedModelCheckpoint(ModelCheckpoint):
    """Small modification on the ModelCheckpoint from pytorch lightning for renaming the last
    epoch."""

    def __init__(self, reduce_after_fit=True, **kwargs):
        super().__init__(**kwargs)
        self.CHECKPOINT_NAME_LAST = self.filename.replace("best_", "last_")
        self.reduce_after_fit = reduce_after_fit

    @rank_zero_only
    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Called at the end of the training process to optionally reduce the size of saved
        checkpoints by removing optimizer states and learning rate schedulers from them.

        This method modifies the checkpoints in-place.
        """
        if self.reduce_after_fit:
            ckpts = os.listdir(self.dirpath)
            ckpts = [ckpt for ckpt in ckpts if ckpt.endswith(".ckpt")]
            for ckpt in ckpts:
                full_ckpt = torch.load(
                    os.path.join(self.dirpath, ckpt), map_location="cpu", weights_only=False
                )
                if "optimizer_states" in full_ckpt:
                    del full_ckpt["optimizer_states"]
                if "lr_schedulers" in full_ckpt:
                    del full_ckpt["lr_schedulers"]
                torch.save(full_ckpt, os.path.join(self.dirpath, ckpt))
