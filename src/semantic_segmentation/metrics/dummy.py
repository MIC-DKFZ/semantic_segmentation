import torch
from torchmetrics import Metric


class DummyMetric(Metric):
    def __init__(self, return_list=False):
        super().__init__()
        self.return_list = return_list
        self.add_state("value_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        correct = torch.abs(preds - target).float().sum()
        self.value_sum += correct
        # self.count += target.numel()
        self.count += len(target)

    def compute(self):
        # if self.return_list:
        #     return torch.tensor([self.value_sum / self.count, self.count / self.value_sum])
        # else:
        return self.value_sum / self.count
        # return self.count
