import albumentations as A
import cv2
import numpy as np
from torch.utils.data import Dataset
from vidata.file_manager import FileManager
from vidata.loaders import BaseLoader
from vidata.task_manager import TaskManager

cv2.setNumThreads(0)  # We have to do this for albumentations


class BaseDataset(Dataset):
    def __init__(
        self,
        image_file_manager: FileManager,
        label_file_manager: FileManager,
        image_loader: BaseLoader,
        label_loader: BaseLoader,
        task_manager: TaskManager,
        transforms: A.BasicTransform | None = None,
        num_samples: int | None = None,
    ):
        self.image_file_manager = image_file_manager
        self.label_file_manager = label_file_manager

        assert len(self.image_file_manager) == len(
            self.label_file_manager
        )  # Number of Images and Labels should match

        self.image_loader = image_loader
        self.label_loader = label_loader
        self.task_manager = task_manager

        self.transforms = transforms
        self.num_samples = num_samples

    def __getitem__(self, idx):
        if self.num_samples is not None:
            # If num_samples is set we want to ensure equal sampling for each file
            idx = np.random.randint(0, len(self.image_file_manager))

        image_file = self.image_file_manager[idx]
        label_file = self.label_file_manager[idx]
        meta = {
            "file_name": self.image_file_manager.name_from_path(image_file, False),
            "label_name": self.label_file_manager.name_from_path(label_file, False),
        }

        image, _ = self.image_loader(image_file)
        label, _ = self.label_loader(label_file)

        if self.transforms is not None:
            target = {"image": image, "mask": label}
            image, label = self.task_manager.apply_transforms(target, self.transforms)
        return image, label, meta

    def __len__(self):
        if self.num_samples is not None:
            return self.num_samples
        else:
            return len(self.image_file_manager)
