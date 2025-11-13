import albumentations as A
import numpy as np


def linspace_or_None(start: float | None, end: float | None, num_bins: int) -> list[float] | None:
    """Generate a list of evenly spaced values between start and end, or return None if start or end
    is None."""
    if start is None or end is None:
        return None
    else:
        return np.linspace(start, end, num_bins)


def int_magnitude(start: float | None, end: float | None, num_bins: int) -> list[int] | None:
    """Generate a list of evenly spaced integers between start and end, rounded to the nearest
    integer.

    Args:
        start (Optional[float]): The start value of the sequence. If None, the function returns None.
        end (Optional[float]): The end value of the sequence. If None, the function returns None.
        num_bins (int): The number of bins (evenly spaced values) to generate between start and end.
    """
    if start is None or end is None:
        return None
    vals = np.linspace(start, end, num_bins)
    return [int(round(v)) for v in vals]


def odd_magnituted(start: float | None, end: float | None, num_bins: int) -> list[int] | None:
    """Generate a list of evenly spaced odd integers between start and end, ensuring all values are
    odd and unique.

    Args:
        start (Optional[float]): The start value of the sequence. If None, the function returns None.
        end (Optional[float]): The end value of the sequence. If None, the function returns None.
        num_bins (int): The number of bins (evenly spaced values) to generate between start and end.
    """
    if start is None or end is None:
        return None
    vals = np.linspace(start, end, num_bins)

    vals = [int(round(val)) for val in vals]
    vals = [val if val % 2 != 0 else val + 1 for val in vals]

    return list(np.unique(vals))


class RandAugment:
    """Base class for RandAugment which applies random transformations to images for data
    augmentation. This class initializes magnitudes for a variety of transformations that can be
    applied to images.

    Methods:
        get_color_transforms(): Returns a list of color transformations.
        get_geometric_transforms(): Returns a list of geometric transformations.
        build_transforms(): Combines color and geometric transformations into a single augmentation pipeline.
    """

    def __init__(
        self,
        N: int,
        M: int,
        contrast: float = 0.9,
        brightness: float = 0.9,
        saturation: float = 0.9,
        hue: float = 0.5,
        solarize: int = 0,
        sharpen: float = 2.0,
        blur: int = 15,
        posterize: int = 1,
        equalize: bool = True,
        invert: bool = True,
        shear: float = 17,
        translate: float = 0.5,
        rotation: float = 90,
        scale: float = 1,
        border_mode: int = 2,
        p: float = 0.5,
        bins: int = 10,
    ):
        """Initializes the RandAugment class with the specified parameters for transformations.

        Args:
            N (int): Number of augmentation transformations to apply.
            M (int): Magnitude for each augmentation transformation.
            contrast (float): Contrast adjustment factor. Default is 0.9.
            brightness (float): Brightness adjustment factor. Default is 0.9.
            saturation (float): Saturation adjustment factor. Default is 0.9.
            hue (float): Hue adjustment factor. Default is 0.5.
            solarize (int): Threshold for solarizing the image. Default is 0.
            sharpen (float): Sharpening factor. Default is 2.0.
            blur (int): Blur factor. Default is 15.
            posterize (int): Number of bits to keep for posterize. Default is 1.
            equalize (bool): Whether to apply equalization. Default is True.
            invert (bool): Whether to apply inversion. Default is True.
            shear (float): Shear factor. Default is 17.
            translate (float): Translation factor. Default is 0.5.
            rotation (float): Rotation factor in degrees. Default is 90.
            scale (float): Scaling factor. Default is 1.
            border_mode (int): Border mode to use for affine transformations. Default is 2 (cv2.BORDER_REFLECT).
            p (float): Probability of applying each transformation. Default is 0.5.
            bins (int): Number of bins for the magnitude. Default is 10.
        """

        self.N = N
        self.M = M
        self.p = p
        self.bins = bins
        self.mode = border_mode

        # Magnitudes for Color Transforms
        self.contrast = linspace_or_None(0.0, contrast, bins)
        self.brightness = linspace_or_None(0.0, brightness, bins)
        self.saturation = linspace_or_None(0.0, saturation, bins)
        self.hue = linspace_or_None(0.0, hue, bins)
        self.solarize = linspace_or_None(255, solarize, bins)
        self.sharpen = linspace_or_None(0.0, sharpen, bins)
        self.blur = odd_magnituted(1, blur, bins)
        self.posterize = int_magnitude(posterize, 8, bins)

        self.equalize = equalize if equalize is not None else False
        self.invert = invert if invert is not None else False

        # Magnitudes for Geometric Transforms
        self.shear = linspace_or_None(0, shear, bins)
        self.translate = linspace_or_None(0, translate, bins)
        self.rotation = linspace_or_None(0, rotation, bins)
        self.scale = linspace_or_None(0, scale, bins)

    def get_color_transforms(self) -> list[A.BasicTransform]:
        """Creates a list of color transformation objects based on the specified magnitude, M.

        Returns:
            List[A.BasicTransform]: List of color transformations.
        """
        transforms = []
        if self.contrast is not None:
            transforms.append(
                A.ColorJitter(
                    brightness=0, contrast=self.contrast[self.M], saturation=0, hue=0, p=self.p
                )
            )
        if self.brightness is not None:
            transforms.append(
                A.ColorJitter(
                    brightness=self.brightness[self.M], contrast=0, saturation=0, hue=0, p=self.p
                )
            )
        if self.saturation is not None:
            transforms.append(
                A.ColorJitter(
                    brightness=0, contrast=0, saturation=self.saturation[self.M], hue=0, p=self.p
                )
            )
        if self.hue is not None:
            transforms.append(
                A.ColorJitter(
                    brightness=0, contrast=0, saturation=0, hue=self.hue[self.M], p=self.p
                )
            )
        if self.solarize is not None:
            transforms.append(A.Solarize(threshold=(self.solarize[self.M], 255), p=self.p))

        if self.sharpen is not None:
            transforms.append(A.UnsharpMask(sigma_limit=self.sharpen[self.M], p=self.p))
        if self.posterize is not None:
            transforms.append(A.Posterize(num_bits=self.posterize[self.M], p=self.p))
        if self.blur is not None:
            transforms.append(A.Blur(blur_limit=self.blur[self.M], p=self.p))
        if self.equalize:
            transforms.append(A.Equalize(mode="pil", p=self.p))
        if self.invert:
            transforms.append(A.InvertImg(p=self.p))
        return transforms

    def get_geometric_transforms(self) -> list[A.BasicTransform]:
        """Creates a list of geometric transformation objects based on the specified magnitude, M.

        Returns:
            List[A.BasicTransform]: List of geometric transformations.
        """
        transforms = []
        if self.shear is not None:
            transforms.append(
                A.Affine(
                    shear={"x": (-self.shear[self.M], self.shear[self.M]), "y": 0},
                    p=self.p,
                    mode=self.mode,
                )
            )
            transforms.append(
                A.Affine(
                    shear={"x": 0, "y": (-self.shear[self.M], self.shear[self.M])},
                    p=self.p,
                    mode=self.mode,
                )
            )
        if self.translate is not None:
            transforms.append(
                A.Affine(
                    translate_percent={
                        "x": (-self.translate[self.M], self.translate[self.M]),
                        "y": 0,
                    },
                    p=self.p,
                    mode=self.mode,
                )
            )
            transforms.append(
                A.Affine(
                    translate_percent={
                        "x": 0,
                        "y": (-self.translate[self.M], self.translate[self.M]),
                    },
                    p=self.p,
                    mode=self.mode,
                )
            )
        if self.rotation is not None:
            transforms.append(
                A.Affine(
                    rotate=(-self.rotation[self.M], self.rotation[self.M]), p=self.p, mode=self.mode
                )
            )
        if self.scale is not None:
            transforms.append(
                A.Affine(
                    scale=(1 - self.scale[self.M], 1 + self.scale[self.M]), p=self.p, mode=self.mode
                )
            )
        return transforms

    def build_transforms(self) -> A.SomeOf:
        """Combines color and geometric transformations into a single augmentation pipeline.

        Returns:
            A.SomeOf: An albumentations composition object with a subset of transformations.
        """
        NoOp = [A.NoOp(p=self.p)]
        color_transforms = self.get_color_transforms()
        geometric_transforms = self.get_geometric_transforms()
        return A.SomeOf(NoOp + color_transforms + geometric_transforms, n=self.N)


def randaugment_pipeline(*args, **kwargs) -> A.SomeOf:
    """Creates a RandAugment object with the given arguments and returns its transformation
    pipeline.

    Args:
        *args: Variable length argument list for positional arguments to RandAugment.
        **kwargs: Arbitrary keyword arguments for RandAugment.

    Returns:
        A.SomeOf: An albumentations composition object with a subset of transformations.
    """
    return RandAugment(*args, **kwargs).build_transforms()
