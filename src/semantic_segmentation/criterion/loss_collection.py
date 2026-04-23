from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf


class LossCollection:
    def __init__(
        self,
        cfg,
        device: torch.device,
    ):
        self.device = device
        weight_key = "multiplier"

        loss_cfg = OmegaConf.to_container(cfg, resolve=True)
        group_multiplier = loss_cfg.pop(weight_key, 1.0)

        self.loss_functions: dict[str, Any] = {}
        self.loss_weights: dict[str, float] = {}
        for name, c in loss_cfg.items():
            if isinstance(c, dict) and "_target_" in c:
                self.loss_weights[name] = c.pop(weight_key, 1.0) * group_multiplier
                if "weight" in c:
                    c["weight"] = torch.tensor(c["weight"])
                self.loss_functions[name] = instantiate(c).to(self.device)

    def __call__(self, pred, target):

        if isinstance(pred, dict):
            pred = list(pred.values())
        if not isinstance(pred, list):
            pred = [pred]

        total_loss = 0.0
        loss_dict = {}
        for i, (x, (name, loss_fn)) in enumerate(
            zip(pred, self.loss_functions.items(), strict=False)
        ):
            weight = self.loss_weights[name]
            loss = loss_fn(x, target.long())
            total_loss += weight * loss
            key = f"{name}_{i}" if len(pred) > 1 else name
            loss_dict[key] = loss
        return total_loss, loss_dict
