import json
import warnings
from pathlib import Path

import albumentations as A
import numpy as np
from vidata.file_manager import FileManager
from vidata.io import load_json, load_jsongz
from vidata.loaders import BaseLoader

from semantic_segmentation.datasets.base_dataset import BaseDataset
from semantic_segmentation.datasets.sampling.sampler import SamplerPreprocessor


def load_file(path: str | Path, class_id: str | None = None):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())

        if class_id is None:
            return None, meta
        elif class_id not in z.files:
            raise ValueError(f"Class id {class_id} not found in {path}")
        else:
            return z[class_id], meta


class SamplingDataset(BaseDataset):
    def __init__(
        self,
        image_file_manager: FileManager,
        label_file_manager: FileManager,
        image_loader: BaseLoader,
        label_loader: BaseLoader,
        sampling_dir: Path,
        transforms: A.BasicTransform | None = None,
        num_samples: int | None = None,
        num_sampling_points: int = 10000,
        random_sampling: float = 0.3,
        ignore_index: int = 255,
        ignore_bg: bool = False,
    ):
        super().__init__(
            image_file_manager,
            label_file_manager,
            image_loader,
            label_loader,
            transforms,
            num_samples,
        )
        self.random_sampling = random_sampling
        self.num_sampling_points = num_sampling_points
        self.sampling_dir = Path(sampling_dir)
        self.ignore_index = ignore_index
        self.ignore_bg = ignore_bg

        self.setup_sampling()

        if (self.sampling_dir / "sampling_class_map.json").exists():
            sampling_map = load_json(self.sampling_dir / "sampling_class_map.json")
        elif (self.sampling_dir / "sampling_class_map.json.gz").exists():
            sampling_map = load_jsongz(self.sampling_dir / "sampling_class_map.json.gz")
        else:
            raise FileNotFoundError("Could not find sampling class map")

        valid_files = {
            self.label_file_manager.name_from_path(i, False) for i in self.label_file_manager
        }

        filtered_map: dict[int, list[str]] = {}
        for k, v_list in sampling_map.items():
            kept = list(set(v_list) & valid_files)
            if kept:
                filtered_map[k] = kept
        self.sampling_map = filtered_map

        self.valid_labels = list(sampling_map.keys())
        self.transforms_sampling = A.Compose(
            [self.transforms], keypoint_params=A.KeypointParams(format="yx")
        )

        self._warned_missing_kp = False

    def setup_sampling(self):
        sam_pre = SamplerPreprocessor(
            self.image_file_manager,
            self.label_file_manager,
            self.label_loader,
            self.sampling_dir,
            self.num_sampling_points,
            ignore_index=self.ignore_index,
            ignore_bg=self.ignore_bg,
        )
        sam_pre.setup()
        sam_pre.collate()

    def sample_data(self):
        # Select Class and File
        cls_id = np.random.choice(self.valid_labels)
        cls_file = np.random.choice(self.sampling_map[cls_id])

        # Select a random coordinate
        sampling_coords, meta = load_file(
            self.sampling_dir / "coords" / f"{cls_file}.npz", f"class_{cls_id}"
        )
        cls_loc = np.random.choice(sampling_coords)
        y, x = np.unravel_index(cls_loc, meta["shape"])

        # Get the image and label files
        lbl_file = self.label_file_manager.path_from_name(meta["label_file"], True)
        img_file = self.image_file_manager.path_from_name(meta["image_file"], True)
        meta = {
            "file_name": self.image_file_manager.get_name(img_file, False),
            "label_name": self.label_file_manager.get_name(lbl_file, False),
        }

        # Load Image and Label
        image, _ = self.image_loader(img_file)
        label, _ = self.label_loader(lbl_file)

        # Sanity Check if coordinate is valid
        assert label[y, x] == int(cls_id)  # Select coordinate does not match the class id
        if self.transforms is not None:
            transformed = self.transforms_sampling(image=image, mask=label, keypoints=[(y, x)])
            image = transformed["image"]
            label = transformed["mask"]
            kp = transformed["keypoints"]

            if len(kp) == 0 and not self._warned_missing_kp:
                warnings.warn(
                    "Sampling Point disappeared during augmentations, check your pipeline",
                    stacklevel=2,
                )
                self._warned_missing_kp = True  # only warn once
        return image, label, meta
        # if self.strict:
        #     # We need to define an area since scaling can lead to rounding errors
        #     kp = transformed["keypoints"][0]
        #     kp_y = int(round(kp[0]))
        #     kp_x = int(round(kp[1]))
        #     y0, y1 = np.clip([kp_y - 1, kp_y + 2], 0, label.shape[0])
        #     x0, x1 = np.clip([kp_x - 1, kp_x + 2], 0, label.shape[1])
        #     region = label[y0:y1, x0:x1]
        #     assert int(cls_id) in region, f"Keypoint near ({kp}) not matching class {cls_id}"

    def __getitem__(self, idx):

        if np.random.random() <= self.random_sampling:
            # Random Sampling
            idx = np.random.randint(0, len(self.image_file_manager))
            image, label, meta = super().__getitem__(idx)
        else:
            # Class Based Sampling
            image, label, meta = self.sample_data()

        return image, label, meta
