import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from vidata.file_manager import FileManager
from vidata.io import save_jsongz
from vidata.loaders import BaseLoader
from vidata.utils.multiprocess import multiprocess_iter


def load_file(path: str | Path, class_id: str | None = None):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(z["meta"].item())

        if class_id is None:
            return None, meta
        elif class_id not in z.files:
            raise ValueError(f"Class id {class_id} not found in {path}")
        else:
            return z[class_id], meta


class SamplerPreprocessor:
    def __init__(
        self,
        image_file_manager: FileManager,
        label_file_manager: FileManager,
        label_loader: BaseLoader,
        output_dir: str | Path,
        num_sampling_points: int = 10000,
        num_processes: int = 16,
        chunk_size: int = 128,
        ignore_index: int = 255,
        ignore_bg: bool = False,
    ):
        self.img_fm = image_file_manager
        self.lbl_fm = label_file_manager
        self.label_loader = label_loader
        self.num_sampling_points = num_sampling_points
        self.num_processes = num_processes
        self.chunk_size = chunk_size
        self.output_dir = Path(output_dir)
        self.ignore_index = ignore_index
        self.ignore_bg = ignore_bg

    def setup_case(self, label_file, image_file):
        meta: dict[str, Any] = {
            "image_file": self.img_fm.name_from_path(image_file, False),
            "label_file": self.lbl_fm.name_from_path(label_file, False),
        }
        output_file = self.output_dir / "coords" / f"{meta['label_file']}.npz"

        label, _ = self.label_loader(label_file)  # [...
        meta["shape"] = label.shape
        counts = np.bincount(label.ravel())  # length = max(label)+1
        unique_vals = np.nonzero(counts)[0]
        counts = counts[unique_vals]

        MAX_PIXELS_PER_CLASS = 1_000_000_000

        idx_max_val = label.shape[0] * label.shape[1]
        idx_dtype = np.uint64
        idx_dtype = np.uint32 if idx_max_val <= np.iinfo(np.int32).max else idx_dtype
        idx_dtype = np.uint16 if idx_max_val <= np.iinfo(np.uint16).max else idx_dtype
        # use_i32 = (label.shape[0] * label.shape[1]) <= np.iinfo(np.int32).max

        self.rng = np.random.default_rng()

        # Remove Background Class and Ignore index if needed
        mask = np.ones(unique_vals.shape, dtype=bool)
        if self.ignore_bg:
            mask &= unique_vals != 0
        if self.ignore_index is not None:
            mask &= unique_vals != self.ignore_index

        unique_vals = unique_vals[mask]
        counts = counts[mask]

        meta["unique"] = unique_vals.tolist()
        meta["counts"] = counts.tolist()

        # Select Point for each Class
        sampled_points: dict[str, np.ndarray] = {}
        for cls in unique_vals:

            # Boolean mask for this class
            mask = label == cls  # binary mask for cls
            flat_idx = np.flatnonzero(mask)  # linear indices where label==cls
            del mask

            n = flat_idx.size  # available pixels in this clas
            # If the candidate pool is astronomically large, thin it by striding
            if n > MAX_PIXELS_PER_CLASS:
                stride = int(np.ceil(n / MAX_PIXELS_PER_CLASS))
                flat_idx = flat_idx[::stride]
                n = flat_idx.size

            # Sample up to K indices without replacement from the pool
            # We do not have to sample more than each 2nd point
            k = min(self.num_sampling_points, max(n // 2, 1))
            sel = self.rng.choice(n, size=k, replace=False)
            chosen_flat = flat_idx[sel].astype(idx_dtype)  # np.int32 if use_i32 else np.int64)

            # Convert to (y, x)
            if chosen_flat.size == 0:
                raise ValueError(f"Sampling preprocessing failed for {label_file} and class {cls}")

            # y, x = np.unravel_index(chosen_flat, label.shape)
            # sampled_points[str(int(cls))] = {"x": x.tolist(), "y": y.tolist()}
            # assert np.all(label[y, x] == cls)

            sampled_points[f"class_{int(cls)}"] = chosen_flat

        output_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(output_file, meta=json.dumps(meta), **sampled_points)

    def setup(self):
        lbl_files = []
        img_files = []
        lbl_names = []
        img_names = []

        # only process files which not already exist
        for lbl_file, img_file in zip(self.lbl_fm, self.img_fm, strict=False):
            _name = self.lbl_fm.name_from_path(lbl_file, False)
            _output = self.output_dir / "coords" / f"{_name}.npz"
            if _output.exists():
                continue
            else:
                lbl_files.append(lbl_file)
                img_files.append(img_file)
                img_names.append(self.img_fm.name_from_path(img_file, False))
                lbl_names.append(self.lbl_fm.name_from_path(lbl_file, False))

        if len(lbl_files) > 0:
            multiprocess_iter(
                self.setup_case,
                [lbl_files, img_files],
                desc="Collect Sampling Points",
                p=self.num_processes,
            )

    def collate(self):
        files = FileManager(self.output_dir / "coords", ".npz", recursive=True)
        data = [load_file(file)[1] for file in files]
        class_to_files = defaultdict(list)
        for entry in data:
            file_name = entry["label_file"]
            for cls in entry["unique"]:
                class_to_files[cls].append(file_name)
        class_to_files = dict(sorted(class_to_files.items()))
        save_jsongz(class_to_files, self.output_dir / "sampling_class_map.json.gz")
