import torch
import torch.nn as nn


class DummyModel(nn.Module):
    def __init__(self, num_classes, device: torch.device = None, *args, **kwargs) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.device = device or torch.device("cpu")
        self.to(self.device)
        self.custom_param = torch.nn.Parameter(torch.tensor(1.0, requires_grad=True))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size = x.shape[0]
        w, h = x.shape[-2:]
        random_output = torch.rand(
            (batch_size, self.num_classes, w, h), device=x.device
        )  # Random scalar per sample
        return self.custom_param * random_output

    def to(self, *args, **kwargs):
        """Moves and/or casts the parameters and buffers of the model."""
        self.device = (
            args[0]
            if isinstance(args[0], torch.device)
            else kwargs.get("device", torch.device("cpu"))
        )
        super().to(*args, **kwargs)
        return self

    # def cuda(self, device=None):
    #     """Moves all model parameters and buffers to the GPU."""
    #     return self.to(torch.device("cuda", device))
    #
    # def cpu(self):
    #     """Moves all model parameters and buffers to the CPU."""
    #     return self.to(torch.device("cpu"))
