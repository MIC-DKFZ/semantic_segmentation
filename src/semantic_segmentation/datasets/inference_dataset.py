import albumentations as A
import cv2
from torch.utils.data import Dataset
from vidata.file_manager import FileManager
from vidata.loaders import BaseLoader

cv2.setNumThreads(0)  # We have to do this for albumentations


class PredictDataset(Dataset):
    def __init__(
        self,
        image_file_manager: FileManager,
        image_loader: BaseLoader,
        transforms: A.BasicTransform | None = None,
    ):
        self.image_file_manager = image_file_manager
        self.image_loader = image_loader
        self.transforms = transforms

    def __getitem__(self, idx):
        image_file = self.image_file_manager[idx]
        meta = {
            "file_name": self.image_file_manager.name_from_path(image_file, False),
        }

        image, _ = self.image_loader(image_file)

        if self.transforms is not None:
            transformed = self.transforms(image=image)
            image = transformed["image"]

        return image, meta

    def __len__(self):
        return len(self.image_file_manager)
