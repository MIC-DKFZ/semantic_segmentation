from typing import Any

import albumentations as A
import cv2
import numpy as np
from albumentations.augmentations.crops.transforms import CropSizeError


class KeypointCrop:
    # mypy: tell it we expect these from the Albumentations base
    height: int
    width: int
    pad_if_needed: bool

    def _get_pad_params(
        self, image_shape: tuple[int, int], target_shape: tuple[int, int]
    ) -> dict[str, int] | None: ...

    def get_params_dependent_on_data(
        self,
        params: dict[str, Any],
        data: dict[str, Any],
    ) -> dict[str, Any]:  # Changed return type to be more flexible
        """Get parameters that depend on input data.

        Args:
            params (dict[str, Any]): Parameters.
            data (dict[str, Any]): Input data.

        Returns:
            dict[str, Any]: Dictionary with parameters.

        """
        if "keypoints" not in data or len(data["keypoints"]) == 0:
            return super().get_params_dependent_on_data(params, data)  # type: ignore[misc]
        image_shape = params["shape"][:2]
        image_height, image_width = image_shape
        kp_x, kp_y = data["keypoints"][0][:2]

        if not self.pad_if_needed and (self.height > image_height or self.width > image_width):
            raise CropSizeError(
                f"Crop size (height, width) exceeds image dimensions (height, width):"
                f" {(self.height, self.width)} vs {image_shape[:2]}",
            )

        # Get padding params first if needed
        pad_params = self._get_pad_params(image_shape, (self.height, self.width))

        # If padding is needed, adjust the image shape for crop calculation
        if pad_params is not None:
            pad_top = pad_params["pad_top"]
            pad_bottom = pad_params["pad_bottom"]
            pad_left = pad_params["pad_left"]
            pad_right = pad_params["pad_right"]

            padded_height = image_height + pad_top + pad_bottom
            padded_width = image_width + pad_left + pad_right
            padded_shape = (padded_height, padded_width)

            # Get the Crop Coordinates
            crop_coords = self._get_crop_params(
                padded_shape, (self.height, self.width), (kp_y, kp_x)
            )
        else:
            # Get the Crop Coordinates
            crop_coords = self._get_crop_params(
                image_shape, (self.height, self.width), (kp_y, kp_x)
            )
        return {
            "crop_coords": crop_coords,
            "pad_params": pad_params,
        }

    # Subclasses must implement this
    def _get_crop_params(
        self,
        image_shape: tuple[int, int],
        target_shape: tuple[int, int],
        keypoint: tuple[int, int],
    ) -> tuple[int, int, int, int]:
        raise NotImplementedError


class KeypointCenterCrop(KeypointCrop, A.CenterCrop):
    def _get_crop_params(
        self, image_shape: tuple[int, int], target_shape: tuple[int, int], keypoint: tuple[int, int]
    ) -> tuple[int, int, int, int]:
        """
        Center Crop around a Keypoint with respecting Image boundaries.
        If no Keypoint is provided fallback to A.CenterCrop.

        Args:
            image_shape (tuple[int, int]):
                Full image shape as (height, width).
            target_shape (tuple[int, int]):
                Desired crop size as (height, width).
            keypoint (tuple[int, int]):
                Keypoint coordinates as (y, x) in pixel units.
        Returns:
            tuple[int, int, int, int]:
                The crop coordinates as (x_min, y_min, x_max, y_max).
        """
        # Unpack keypoint and target crop shape (Y, X) or (H, W)
        kp_y, kp_x = keypoint
        height, width = target_shape

        # Center crop window around keypoint
        min_x = int(kp_x - width // 2)
        max_x = int(min_x + width)
        min_y = int(kp_y - height // 2)
        max_y = int(min_y + height)

        if min_x < 0:
            min_x = 0
            max_x = width
        elif max_x > image_shape[1]:
            max_x = image_shape[1]
            min_x = image_shape[1] - width

        if min_y < 0:
            min_y = 0
            max_y = height
        elif max_y > image_shape[0]:
            max_y = image_shape[0]
            min_y = image_shape[0] - height

        # Return final crop coordinates with random offset applied
        return (min_x, min_y, max_x, max_y)


class KeypointRandomCrop(KeypointCrop, A.RandomCrop):
    """
    Randomly crop the image around a specified keypoint while ensuring
    that the keypoint remains visible and approximately centered in the crop.

    This transform is designed for tasks where a specific keypoint (e.g., a region
    of interest, organ center, or annotation point) must always be included in the
    crop region. It behaves similarly to :class:`albumentations.RandomCrop` but
    modifies the crop window so that it is randomly shifted around the keypoint
    within a constrained offset range (`offset_factor`).

    If **no keypoints** are provided in the input data, this transform falls back
    to the standard :class:`albumentations.RandomCrop` behavior — performing a
    fully random crop independent of keypoint locations.

    Unlike standard `RandomCrop`, this version:
        - Guarantees the keypoint stays inside the crop.
        - Applies a limited random offset to vary the crop position.
        - Optionally pads the image before cropping (no padding beyond that).
    """

    def __init__(
        self,
        height: int,
        width: int,
        pad_if_needed: bool = False,
        pad_position="center",
        border_mode=cv2.BORDER_CONSTANT,
        fill: tuple[float, ...] | float = 0.0,
        fill_mask: tuple[float, ...] | float = 0,
        offset_factor: float = 0.5,
        p: float = 1.0,
    ):
        super().__init__(
            height=height,
            width=width,
            pad_if_needed=pad_if_needed,
            pad_position=pad_position,
            border_mode=border_mode,
            fill=fill,
            fill_mask=fill_mask,
            p=p,
        )
        self.offset_factor = offset_factor

    def _get_crop_params(
        self, image_shape: tuple[int, int], target_shape: tuple[int, int], keypoint: tuple[int, int]
    ) -> tuple[int, int, int, int]:
        """
        Compute random crop coordinates centered approximately around a keypoint,
        ensuring the crop remains fully within the image.

        This function starts with a crop window of size `target_shape` centered
        exactly on the given `keypoint`, then randomly shifts it within a bounded
        range proportional to the crop size (`offset_factor`). The valid range
        is clipped to ensure the crop does not exceed image boundaries
        NOTE: expects image_shape >= target_shape.

        Args:
            image_shape (tuple[int, int]):
                Full image shape as (height, width).
            target_shape (tuple[int, int]):
                Desired crop size as (height, width).
            keypoint (tuple[int, int]):
                Keypoint coordinates as (y, x) in pixel units.
        Returns:
            tuple[int, int, int, int]:
                The crop coordinates as (x_min, y_min, x_max, y_max).
        """
        # Unpack keypoint and target crop shape (Y, X) or (H, W)
        kp_y, kp_x = keypoint
        height, width = target_shape

        # Center crop window around keypoint
        min_x = int(kp_x - width // 2)
        max_x = int(min_x + width)
        min_y = int(kp_y - height // 2)
        max_y = int(min_y + height)

        # Compute maximum random offset range based on crop size
        offset_x = int(np.floor(width // 2 * self.offset_factor))
        offset_y = int(np.floor(height // 2 * self.offset_factor))

        # Determine allowed offset range so crop stays within image boundaries
        range_x = [
            -min(min_x, offset_x),
            min(image_shape[1] - max_x, offset_x),
        ]
        range_y = [
            -min(min_y, offset_y),
            min(image_shape[0] - max_y, offset_y),
        ]

        # Problem 1: If range[0] > offset -> invalid range (clamp to single value)
        range_x[1] = range_x[0] if range_x[0] > offset_x else range_x[1]
        range_y[1] = range_y[0] if range_y[0] > offset_y else range_y[1]

        # Problem 2: If range[1] < -offset -> invalid range (clamp to single value)
        range_x[0] = range_x[1] if range_x[1] < -offset_x else range_x[0]
        range_y[0] = range_y[1] if range_y[1] < -offset_y else range_y[0]

        # Sample random offset within valid range
        rndm_offset_x = self.py_random.randint(range_x[0], range_x[1])
        rndm_offset_y = self.py_random.randint(range_y[0], range_y[1])

        # Return final crop coordinates with random offset applied
        return (
            min_x + rndm_offset_x,
            min_y + rndm_offset_y,
            max_x + rndm_offset_x,
            max_y + rndm_offset_y,
        )

    # def get_params_dependent_on_data(
    #     self,
    #     params: dict[str, Any],
    #     data: dict[str, Any],
    # ) -> dict[str, Any]:  # Changed return type to be more flexible
    #     """Get parameters that depend on input data.
    #
    #     Args:
    #         params (dict[str, Any]): Parameters.
    #         data (dict[str, Any]): Input data.
    #
    #     Returns:
    #         dict[str, Any]: Dictionary with parameters.
    #
    #     """
    #     if "keypoints" not in data:
    #         return super().get_params_dependent_on_data(params, data)
    #     image_shape = params["shape"][:2]
    #     image_height, image_width = image_shape
    #     kp_x, kp_y = data["keypoints"][0][:2]
    #
    #     if not self.pad_if_needed and (self.height > image_height or self.width > image_width):
    #         raise CropSizeError(
    #             f"Crop size (height, width) exceeds image dimensions (height, width):"
    #             f" {(self.height, self.width)} vs {image_shape[:2]}",
    #         )
    #
    #     # Get padding params first if needed
    #     pad_params = self._get_pad_params(image_shape, (self.height, self.width))
    #
    #     # If padding is needed, adjust the image shape for crop calculation
    #     if pad_params is not None:
    #         pad_top = pad_params["pad_top"]
    #         pad_bottom = pad_params["pad_bottom"]
    #         pad_left = pad_params["pad_left"]
    #         pad_right = pad_params["pad_right"]
    #
    #         padded_height = image_height + pad_top + pad_bottom
    #         padded_width = image_width + pad_left + pad_right
    #         padded_shape = (padded_height, padded_width)
    #
    #         # Get the Crop Coordinates
    #         crop_coords = self._get_crop_params(
    #             padded_shape, (self.height, self.width), (kp_y, kp_x)
    #         )
    #     else:
    #         # Get the Crop Coordinates
    #         crop_coords = self._get_crop_params(
    #             image_shape, (self.height, self.width), (kp_y, kp_x)
    #         )
    #     return {
    #         "crop_coords": crop_coords,
    #         "pad_params": pad_params,
    #     }
