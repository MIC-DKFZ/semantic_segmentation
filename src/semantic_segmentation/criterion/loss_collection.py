from hydra.utils import instantiate
from omegaconf import ListConfig, OmegaConf


class LossCollection:
    def __init__(self, cfg):
        self.loss_groups = []
        self.loss_weights = []
        weight_key = "multiplier"

        if not isinstance(cfg, (list | ListConfig)):
            cfg = [cfg]

        for loss_cfg in cfg:
            OmegaConf.set_struct(loss_cfg, False)
            group_multiplier = loss_cfg.pop(weight_key, 1.0)

            loss_fns = {}
            weights = {}
            for name, c in loss_cfg.items():
                weights[name] = c.pop(weight_key, 1.0) * group_multiplier
                loss_fns[name] = instantiate(c)
            self.loss_groups.append(loss_fns)
            self.loss_weights.append(weights)

    def __call__(self, pred, target):
        if isinstance(input, dict):
            pred = list(pred.values())
        if not isinstance(pred, list):
            pred = [pred]

        total_loss = 0.0
        loss_dict = {}
        for i, (x, losses, weights) in enumerate(
            zip(pred, self.loss_groups, self.loss_weights, strict=False)
        ):
            for name, loss_fn in losses.items():
                weight = weights[name]
                loss = loss_fn(x, target.long())
                total_loss += weight * loss
                key = f"{name}_{i}" if len(pred) > 1 else name
                loss_dict[key] = loss
        return total_loss, loss_dict
