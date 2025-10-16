import torch
import torch.nn as nn


class DummyLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, y, *args, **kwargs):
        # loss = torch.tensor(random.uniform(0.5, 2.0), requires_grad=True, device=input.device)
        random_target = torch.rand_like(y)
        loss = torch.mean((y - random_target) ** 2)

        return loss
