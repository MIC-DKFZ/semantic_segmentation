import torch
from torch.utils.data import Dataset


class DummyDataset(Dataset):
    def __init__(
        self,
        num_samples=9991,
        image_shape=(3, 128, 128),
        return_labels=True,
        augmentation=None,
        split="",
        root=None,
        *args,
        **kwargs,
    ):
        """
        Args:
            num_samples (int): Number of samples in the dataset.
            image_shape (tuple): Shape of each input tensor (C, H, W).
            return_labels (bool): Whether to also return dummy labels.
        """
        self.num_samples = num_samples
        self.image_shape = image_shape
        self.return_labels = return_labels

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        x = torch.rand(self.image_shape, dtype=torch.float32)  # Random image
        if self.return_labels:
            y = torch.rand(1).item()  # Random scalar label
            return x, y
        return x
