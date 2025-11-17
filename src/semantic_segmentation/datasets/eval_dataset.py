import albumentations as A
import cv2
from torch.utils.data import Dataset
from vidata.file_manager import FileManager
from vidata.loaders import BaseLoader

cv2.setNumThreads(0)  # We have to do this for albumentations


class EvalDataset(Dataset):
    def __init__(
        self,
        image_file_manager: FileManager,
        label_file_manager: FileManager,
        image_loader: BaseLoader,
        label_loader: BaseLoader,
        transforms: A.BasicTransform | None = None,
    ):
        self.image_file_manager = image_file_manager
        self.label_file_manager = label_file_manager

        assert len(self.image_file_manager) == len(
            self.label_file_manager
        )  # Number of Images and Labels should match

        self.image_loader = image_loader
        self.label_loader = label_loader
        self.transforms = transforms

    def __getitem__(self, idx):
        image_file = self.image_file_manager[idx]
        label_file = self.label_file_manager[idx]
        meta = {
            "file_name": self.image_file_manager.name_from_path(image_file, False),
            "label_name": self.label_file_manager.name_from_path(label_file, False),
        }

        image, _ = self.image_loader(image_file)
        label, _ = self.label_loader(label_file)

        if self.transforms is not None:
            transformed = self.transforms(image=image, mask=label)
            image = transformed["image"]
            label = transformed["mask"]

        return image, label, meta

    def __len__(self):
        return len(self.image_file_manager)
