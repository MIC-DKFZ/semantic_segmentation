import albumentations as A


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
