import albumentations as A

from semantic_segmentation.augmentations.transforms.keypointcrop import KeypointSafeRandomCrop


def shape_pipeline(
    crop: tuple[int, int] | None = None,
    resize: tuple[int, int] | None = None,
    scale: float | tuple[float, float] | None = None,
    border_mode: int = 2,
    pad_value: int = 0,
    pad_mask: int = 255,
) -> A.Compose:
    """
    Target: Get the data into the desired shape.
    Building an augmentation pipeline which uses padding/cropping or resize to get the data into the
    desired shape.
    A: Scale with no change in size
    B: Resize to the desired size - Scale with no change in size
    C: Scale with change in size - Pad/Crop to desired size

    Comment:
        A.Affine(scale=...) scale = 1.0 -> no change
        A.RandomScale(scale=...) scale = 0.0 -> no change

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

    assert not (crop and resize)  # It makes no sense to use resizing and cropping
    transforms = []
    if scale is not None and resize is None and crop is None:
        # This scaling does not change the image dimensions
        transforms.append(
            A.Affine(scale=scale, p=1.0, mode=border_mode, keep_ratio=True, balanced_scale=True)
        )

    elif resize is not None:
        transforms.append(A.Resize(height=resize[0], width=resize[1], p=1.0))
        if scale is not None:
            # This scaling does not change the image dimensions
            transforms.append(A.Affine(scale=scale, p=1.0, mode=border_mode, keep_ratio=True))

    elif crop is not None:
        if scale is not None:
            # This scaling does change the image dimensions
            scale_limit = scale - 1 if isinstance(scale, float) else tuple([s - 1 for s in scale])
            transforms.append(A.RandomScale(scale_limit=scale_limit, p=1.0))
        transforms.append(
            A.PadIfNeeded(
                min_height=crop[0],
                min_width=crop[1],
                border_mode=border_mode,
                fill=pad_value,
                fill_mask=pad_mask,
                p=1.0,
            )
        )
        transforms.append(KeypointSafeRandomCrop(height=crop[0], width=crop[1], p=1.0))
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


def spatial_pipeline(
    shear: float | None = 10,
    translate: float | None = 0.15,
    rotate: float | None = 15,
    rot90: bool | None = False,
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
        transforms.append(A.Affine(shear={"x": (-shear, shear), "y": 0}, p=p / 2, mode=border_mode))
        transforms.append(A.Affine(shear={"x": 0, "y": (-shear, shear)}, p=p / 2, mode=border_mode))

    if translate is not None:
        transforms.append(
            A.Affine(
                translate_percent={"x": (-translate, translate), "y": 0}, p=p / 2, mode=border_mode
            )
        )
        transforms.append(
            A.Affine(
                translate_percent={"x": 0, "y": (-translate, translate)}, p=p / 2, mode=border_mode
            )
        )
    if rotate is not None:
        transforms.append(A.Affine(rotate=(-rotate, rotate), p=p, mode=border_mode))

    if rot90 is not None and rot90:
        transforms.append(A.RandomRotate90(p=0.5))

    return A.Compose(transforms)


def color_pipeline(
    brightness: float = 0.33,
    contrast: float = 0.33,
    gamma: tuple[int, int] = (80, 120),
    saturation: float = 0.33,
    hue: float = 0.15,
    noise: tuple[float, float] = (0.0, 0.2),
    blur: tuple[int, int] = (3, 7),
    p: float = 0.4,
) -> A.Compose:
    """Constructs an Albumentations augmentation pipeline with basic color transformations including
    brightness, contrast, gamma correction, saturation adjustments, hue adjustments, and noise
    addition.

    Parameters:
        brightness (Optional[float]): Factor for adjusting brightness. A higher value increases the brightness range.
            Default is 0.33, which moderately adjusts brightness.
        contrast (Optional[float]): Factor for adjusting contrast. A higher value increases the contrast range.
            Default is 0.33, which moderately adjusts contrast.
        gamma (Tuple[int, int]): Gamma correction range. The first value is the lower limit and the second
            value is the upper limit for gamma correction. Default is (80, 120), which adjusts gamma within this range.
        saturation (Optional[float]): Factor for adjusting saturation. A higher value increases the saturation range.
            Default is 0.33, which moderately adjusts saturation.
        hue (Optional[float]): Factor for adjusting hue. A higher value increases the hue range.
            Default is 0.15, which moderately adjusts hue.
        noise (Tuple[int, int]): Range for adding Gaussian noise. The first value is the lower limit and the second
            value is the upper limit for noise variance. Default is (10, 50), which adds noise within this range.
        blur (Optional[Tuple[int, int]]): Range for applying Gaussian blur. The first value is the lower limit and the second
            value is the upper limit for the kernel size. Default is (3, 7), which applies blur within this range.
        p (float): Probability of applying each individual augmentation. Default is 0.4.
    """
    transforms = []

    if brightness is not None:
        # transforms.append(
        #     A.RandomBrightnessContrast(brightness_limit=brightness, contrast_limit=0, p=p)
        # )
        transforms.append(
            A.ColorJitter(saturation=0, brightness=brightness, contrast=0, hue=0, p=p)
        )

    if contrast is not None:
        # transforms.append(
        #     A.RandomBrightnessContrast(brightness_limit=0, contrast_limit=contrast, p=p)
        # )
        transforms.append(A.ColorJitter(saturation=0, brightness=0, contrast=contrast, hue=0, p=p))

    if gamma is not None:
        transforms.append(A.RandomGamma(gamma_limit=gamma, p=p))

    if saturation is not None:
        transforms.append(
            A.ColorJitter(saturation=saturation, brightness=0, contrast=0, hue=0, p=p)
        )

    if hue is not None:
        transforms.append(A.ColorJitter(hue=hue, saturation=0, brightness=0, contrast=0, p=p))

    if noise is not None:
        transforms.append(A.GaussNoise(std_range=noise, p=p))

    if blur is not None:
        A.GaussianBlur(blur_limit=blur, p=p)

    return A.Compose(transforms)
