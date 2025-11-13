from typing import Literal

import albumentations as A

from semantic_segmentation.augmentations.transforms.balanced_scale import BalancedRandomScale
from semantic_segmentation.augmentations.transforms.keypoint_crop import KeypointRandomCrop


def shape_val_pipeline(
    target_size: tuple[int, int],
    policy: Literal["crop_pad", "resize", "resize_short_crop"] | None,
    border_mode: int = 0,
    pad_value: int = 0,
    pad_mask: int = 255,
) -> A.Compose:
    """
    border_mode:
        Border Mode for geometric transforms
        BORDER_CONSTANT    = 0,
        BORDER_REPLICATE   = 1,
        BORDER_REFLECT     = 2,
        BORDER_WRAP        = 3,
        BORDER_REFLECT_101 = 4,
        BORDER_TRANSPARENT = 5,
        BORDER_REFLECT101  = BORDER_REFLECT_101,
        BORDER_DEFAULT     = BORDER_REFLECT_101,
        BORDER_ISOLATED    = 16,

    """
    transforms = []
    if policy is None:
        pass
    elif policy == "resize":
        # Resize to target size and (optional) scale with keeping the image dimension afterwar
        transforms.append(A.Resize(height=target_size[0], width=target_size[1], p=1.0))
    elif policy == "crop_pad":
        # Random Crop the Image (use the keypoint safe version for sampling)
        transforms.append(
            KeypointRandomCrop(
                height=target_size[0],
                width=target_size[1],
                pad_if_needed=True,
                border_mode=border_mode,
                fill=pad_value,
                fill_mask=pad_mask,
                p=1.0,
            )
        )
    elif policy == "resize_short_crop":
        # Resize the shorter size to the target size and (optional) scale with keeping the image dimension afterwar
        transforms.append(A.SmallestMaxSize(max_size_hw=target_size, p=1.0))
        # Random Crop the Image (use the keypoint safe version for sampling)
        transforms.append(
            KeypointRandomCrop(
                height=target_size[0],
                width=target_size[1],
                pad_if_needed=True,
                border_mode=border_mode,
                fill=pad_value,
                fill_mask=pad_mask,
                p=1.0,
            )
        )

    else:
        raise ValueError(
            f"Unknown augmentation policy {policy}, use one of 'crop_pad', 'resize' or 'resize_short_crop'"
        )
    return A.Compose(transforms)


def shape_train_pipeline(
    target_size: tuple[int, int],
    policy: Literal["crop_pad", "resize", "resize_short_crop"] | None,
    scale: float | tuple[float, float] | None = None,
    border_mode: int = 2,
    pad_value: int = 0,
    pad_mask: int = 255,
) -> A.Compose:
    """
    border_mode:
        Border Mode for geometric transforms
        BORDER_CONSTANT    = 0,
        BORDER_REPLICATE   = 1,
        BORDER_REFLECT     = 2,
        BORDER_WRAP        = 3,
        BORDER_REFLECT_101 = 4,
        BORDER_TRANSPARENT = 5,
        BORDER_REFLECT101  = BORDER_REFLECT_101,
        BORDER_DEFAULT     = BORDER_REFLECT_101,
        BORDER_ISOLATED    = 16,

    """
    transforms = []
    if policy is None:
        if scale is not None:
            # (optional) Scale with keeping the image dimension
            transforms.append(
                A.Affine(
                    scale=scale,
                    p=1.0,
                    border_mode=border_mode,
                    keep_ratio=True,
                    balanced_scale=True,
                )
            )
    elif policy == "resize":
        # Resize to target size and (optional) scale with keeping the image dimension afterwar
        transforms.append(A.Resize(height=target_size[0], width=target_size[1], p=1.0))
        if scale is not None:
            transforms.append(
                A.Affine(
                    scale=scale,
                    p=1.0,
                    border_mode=border_mode,
                    keep_ratio=True,
                    balanced_scale=True,
                )
            )
    elif policy == "crop_pad":
        if scale is not None:
            # (optional) Scale with changing the image dimension
            scale_limit = scale - 1 if isinstance(scale, float) else tuple([s - 1 for s in scale])
            # Use the balanced version
            transforms.append(BalancedRandomScale(scale_limit=scale_limit, p=1.0))
        # Random Crop the Image (use the keypoint safe version for sampling)
        transforms.append(
            KeypointRandomCrop(
                height=target_size[0],
                width=target_size[1],
                pad_if_needed=True,
                border_mode=border_mode,
                fill=pad_value,
                fill_mask=pad_mask,
                p=1.0,
            )
        )
    elif policy == "resize_short_crop":
        # Resize the shorter size to the target size and (optional) scale with keeping the image dimension afterwar
        transforms.append(A.SmallestMaxSize(max_size_hw=target_size, p=1.0))
        if scale is not None:
            # (optional) Scale with changing the image dimension
            scale_limit = scale - 1 if isinstance(scale, float) else tuple([s - 1 for s in scale])
            # Use the balanced version
            transforms.append(BalancedRandomScale(scale_limit=scale_limit, p=1.0))
        # Random Crop the Image (use the keypoint safe version for sampling)
        transforms.append(
            KeypointRandomCrop(
                height=target_size[0],
                width=target_size[1],
                pad_if_needed=True,
                border_mode=border_mode,
                fill=pad_value,
                fill_mask=pad_mask,
                p=1.0,
            )
        )

    else:
        raise ValueError(
            f"Unknown augmentation policy {policy}, use one of 'crop_pad', 'resize' or 'resize_short_crop'"
        )
    return A.Compose(transforms)
