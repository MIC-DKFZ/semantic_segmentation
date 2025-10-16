import torch
from omegaconf import DictConfig

from torchmetrics import MaxMetric, MetricCollection, MinMetric
import hydra

class MetricModule:
    """
    init the metrics
    update, compute and reset metric
    log metric
    manage train,val,test ...
    manage_best_metric

    """
    def __init__(self, metric_cfg: DictConfig):
        self.target_metric = ...
        self.interval = ... # step | epoch TODO
        self.metric_mode = ... # min | max
        self.on_train = ...
        self.on_val = ...
        self.on_test = ...

        self.metric_dict= {}
        self.metric_best_dict= {}

        for stage,flag in [("train",self.on_train),("val",self.on_val),("test",self.on_test)]:
            if flag:
                self.metric_dict[stage] = MetricCollection({
                    name: hydra.utils.instantiate(metric_cfg)
                    for name, metric_cfg in metric_cfg.items()
                    if isinstance(metric_cfg, DictConfig) and "_target_" in metric_cfg
                })

                if self.metric_mode == "min":
                    self.metric_best_dict[stage] = MinMetric()
                elif self.metric_mode == "max":
                    self.metric_best_dict[stage] = MaxMetric()
                else:
                    raise NotImplementedError(f"Metric Mode {self.metric_mode} not implemented.")



        pass

    def get_best(self):
        return self.metric_best_dict.compute()
    def get_last(self):
        pass

    def compute(self, preds: torch.Tensor, target: torch.Tensor, stage:str):
        if stage in self.metric_dict:
            return self.metric_dict[stage].compute(preds, target)
        else:
            return None

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        pass

    def reset(self):
        pass