from typing import Literal

import albumentations as A

from semantic_segmentation.augmentations.transforms.balanced_scale import BalancedRandomScale
from semantic_segmentation.augmentations.transforms.keypoint_crop import (
    KeypointRandomCrop,
)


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
            # transforms.append(
            #     A.Affine(
            #         scale=scale,
            #         p=1.0,
            #         border_mode=border_mode,
            #         keep_ratio=True,
            #         balanced_scale=True,
            #     )
            # )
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


def flip_pipeline(
    hflip: bool | None = None,
    vflip: bool | None = None,
    p: float = 0.5,
) -> A.Compose:
    """Constructs an Albumentations augmentation pipeline with flipping transformations.

    Args:
        hflip (Optional[bool]): Whether to apply horizontal flip. If None, defaults to False.
        vflip (Optional[bool]): Whether to apply vertical flip. If None, defaults to False.
        p (Optional[float]): Probability of applying flipping.
    """
    transforms = []
    hflip = hflip if hflip is not None else False
    vflip = vflip if vflip is not None else False
    if hflip:
        transforms.append(A.HorizontalFlip(p=p if vflip else p / 2))

    if vflip:
        transforms.append(A.VerticalFlip(p=p if hflip else p / 2))
    return A.Compose(transforms)


def color_spatial_pipeline(
    contrast: float = 0.9,
    brightness: float = 0.9,
    saturation: float = 0.9,
    hue: float = 0.5,
    gamma: int = 90,
    blur: int = 12,
    noise: float = 0.3,
    shear: float | None = 20,
    translate: float | None = 0.5,
    rotate: float | None = 90,
    border_mode: int = 2,
    color_intensity: float = 0.3,
    spatial_intensity: float = 0.3,
    color_p: float = 1.0,
    spatial_p: float = 1.0,
    num_ops: int | None = 3,
):
    transforms = []
    if spatial_intensity > 0.0:
        spatial_transform = spatial_pipeline(
            shear=shear,
            translate=translate,
            rotate=rotate,
            intensity=spatial_intensity,
            border_mode=border_mode,
            p=spatial_p,
        )
        transforms += spatial_transform.transforms
    if color_intensity > 0.0:
        color_transforms = color_pipeline(
            contrast=contrast,
            brightness=brightness,
            saturation=saturation,
            hue=hue,
            gamma=gamma,
            blur=blur,
            noise=noise,
            intensity=color_intensity,
            p=color_p,
        )
        transforms += color_transforms.transforms

    if num_ops is not None:
        transforms.append(A.NoOp(p=max(color_p, spatial_p)))
        transforms = A.SomeOf(transforms, n=num_ops)
    else:
        transforms = A.Compose(transforms)

    return transforms


def spatial_pipeline(
    shear: float | None = 20,
    translate: float | None = 0.5,
    rotate: float | None = 90,
    intensity: float = 0.3,
    border_mode: int = 2,
    p: float = 0.5,
) -> A.Compose:
    """Constructs an Albumentations augmentation pipeline with spatial transformations including
    shear, translation, rotation, and 90-degree rotations. Not changing the image dimensions.

    Args:
        shear (Optional[float]): Maximum shear angle in degrees. If None, no shear is applied.
            Default is 10.
        translate (Optional[float]): Maximum translation as a fraction of image size. If None, no translation is applied.
            Default is 0.15.
        rotate (Optional[float]): Maximum rotation angle in degrees. If None, no rotation is applied.
            Default is 15.
        rot90 (Optional[bool]): Whether to apply random 90-degree rotations. If None, no 90-degree rotations are applied.
            Default is False. Only use for squared images sice this changes dimensions otherwise
        border_mode (int): Pixel extrapolation method. Possible values are:
            0 (cv2.BORDER_CONSTANT): Pad with a constant value.
            1 (cv2.BORDER_REPLICATE): Repeat the border pixels.
            2 (cv2.BORDER_REFLECT): Reflect the border pixels.
            3 (cv2.BORDER_WRAP): Wrap around the border pixels.
            Default is 2 (cv2.BORDER_REFLECT).
        p (float): Probability of applying each individual transformation. Default is 0.4.

    Returns:
        A.Compose: An Albumentations.Compose object representing the augmentation pipeline with the specified spatial transformations.
    """
    transforms = []
    if shear is not None:
        shear = int(round(shear * intensity))
        transforms.append(
            A.Affine(shear={"x": (-shear, shear), "y": 0}, p=p, border_mode=border_mode)
        )
        transforms.append(
            A.Affine(shear={"x": 0, "y": (-shear, shear)}, p=p, border_mode=border_mode)
        )
    if translate is not None:
        translate = translate * intensity
        transforms.append(
            A.Affine(
                translate_percent={"x": (-translate, translate), "y": 0},
                p=p,
                border_mode=border_mode,
            )
        )
        transforms.append(
            A.Affine(
                translate_percent={"x": 0, "y": (-translate, translate)},
                p=p,
                border_mode=border_mode,
            )
        )
    if rotate is not None:
        rotate = int(round(rotate * intensity))
        transforms.append(A.Affine(rotate=(-rotate, rotate), p=p, border_mode=border_mode))

    return A.Compose(transforms)


def color_pipeline(
    contrast: float = 0.9,
    brightness: float = 0.9,
    saturation: float = 0.9,
    hue: float = 0.5,
    gamma: int = 90,
    blur: int = 12,
    noise: float = 0.3,
    intensity=0.3,
    p: float = 1.0,
) -> A.Compose:

    transforms = []

    if contrast is not None:
        transforms.append(
            A.ColorJitter(brightness=0, contrast=contrast * intensity, saturation=0, hue=0, p=p)
        )
    if brightness is not None:
        transforms.append(
            A.ColorJitter(brightness=brightness * intensity, contrast=0, saturation=0, hue=0, p=p)
        )
    if saturation is not None:
        transforms.append(
            A.ColorJitter(brightness=0, contrast=0, saturation=saturation * intensity, hue=0, p=p)
        )
    if hue is not None:
        transforms.append(
            A.ColorJitter(brightness=0, contrast=0, saturation=0, hue=hue * intensity, p=p)
        )
    if gamma is not None:
        transforms.append(
            A.RandomGamma(gamma_limit=(100 - gamma * intensity, 100 + gamma * intensity), p=p)
        )
    if blur is not None:
        A.GaussianBlur(blur_limit=int(round(blur * intensity)), p=p)
    if noise is not None:
        transforms.append(A.GaussNoise(std_range=(0, noise * intensity), p=p))

    return A.Compose(transforms)
