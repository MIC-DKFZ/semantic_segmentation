from torch.utils.data import Dataset


class Patch_Dataset(Dataset):
    def __init__(self, sampler, transforms):
        self.sampler = sampler
        self.transforms = transforms

    def __getitem__(self, idx):
        patch, patch_bbox = self.sampler.__getitem__(idx)
        # Preprocess patch
        if self.transforms is not None:
            transformed = self.transforms(image=patch)
            patch = transformed["image"]
        return patch, patch_bbox

    def __len__(self):
        return len(self.sampler)
