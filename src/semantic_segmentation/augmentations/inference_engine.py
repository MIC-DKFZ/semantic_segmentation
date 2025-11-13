import albumentations.augmentations.geometric.functional as fgeometric
import torch
from numpy.typing import NDArray
from torch import Tensor

from semantic_segmentation.augmentations.transforms.crop import crop_tensor
from semantic_segmentation.augmentations.transforms.resize import resize_tensor
from semantic_segmentation.augmentations.transforms.scale import scale_tensor


class InferenceEngine:
    def __init__(self):
        pass

    def aggregate_prediction(self, pred_1: Tensor, pred_2: Tensor) -> Tensor:
        if pred_1 is None:
            return pred_2
        elif pred_2 is None:
            return pred_1
        else:
            return pred_1 + pred_2

    def reduce_prediction(self, pred: torch.Tensor, number: int):
        return pred / number

    # --- Resize --- #
    def resize_params(self, image_size: tuple[int, ...], target_size: tuple[int, int], policy: str):
        img_h, img_w = image_size[:2]
        height, width = target_size

        if policy == "resize":
            params_fw = {"target_shape": (height, width), "interpolation": 1}
            params_bw = {"size": (img_h, img_w)}
        elif policy == "resize_short_crop":
            _scale = max(height / img_h, width / img_w)
            params_fw = {
                "target_shape": (int(img_h * _scale), int(img_w * _scale)),
                "interpolation": 1,
            }
            params_bw = {"size": (img_h, img_w)}
        elif policy == "crop_pad":
            params_fw = None
            params_bw = None
        else:
            raise ValueError(f"Unknown policy {policy}")

        return params_fw, params_bw

    def resize_fw(self, data: NDArray, params: dict | None) -> NDArray:
        if params is not None:
            return fgeometric.resize(data, **params)
        else:
            return data

    def resize_bw(self, data: Tensor, params: dict | None) -> Tensor:
        if params is not None:
            return resize_tensor(data, **params)
        else:
            return data

    # --- Pad/Crop --- #
    def pad_crop_params(
        self, image_size: tuple[int, ...], target_size: tuple[int, int], policy: str
    ):
        img_h, img_w = image_size[0:2]
        height, width = target_size

        if policy == "resize" or policy == "resize_short_crop":
            params_fw = None
            params_bw = None
        elif policy == "crop_pad":
            if img_h >= height and img_w >= width:
                params_fw = None
                params_bw = None
            else:
                min_h = max(0, (height - img_h) // 2)
                min_w = max(0, (width - img_w) // 2)
                max_h = max(0, height - (min_h + img_h))
                max_w = max(0, width - (min_w + img_w))

                params_fw = {
                    "h_pad_top": min_h,
                    "h_pad_bottom": max_h,
                    "w_pad_left": min_w,
                    "w_pad_right": max_w,
                    "border_mode": 0,
                    "value": 0,
                }
                params_bw = {
                    "x_min": min_w,
                    "y_min": min_h,
                    "x_max": min_w + img_w,
                    "y_max": min_h + img_h,
                }
        else:
            raise ValueError(f"Unknown policy {policy}")

        return params_fw, params_bw

    def pad_crop_fw(self, data: NDArray, params: dict | None) -> NDArray:
        if params is not None:
            return fgeometric.pad_with_params(data, **params)
        else:
            return data

    def pad_crop_bw(self, data: Tensor, params: dict | None) -> Tensor:
        if params is not None:
            return crop_tensor(data, **params)
        else:
            return data

    # --- Scale --- #
    def scale_params(self, image_size: tuple[int, ...], scale: float):
        if scale != 1:
            img_h, img_w = image_size[-2:]
            params_fw = {"scale_factor": scale}
            params_bw = {"size": (img_h, img_w)}
        else:
            params_fw = None
            params_bw = None
        return params_fw, params_bw

    def scale_fw(self, data: Tensor, params: dict | None) -> Tensor:
        if params is not None:
            return scale_tensor(data, **params)
        else:
            return data

    def scale_bw(self, data: Tensor, params: dict | None) -> Tensor:
        if params is not None:
            return resize_tensor(data, **params)
        else:
            return data

    # --- Flip --- #
    def flip_params(self, axis):
        if len(axis) > 0:
            params_fw = {"dims": axis}
            params_bw = {"dims": axis}
        else:
            params_fw = None
            params_bw = None
        return params_fw, params_bw

    def flip_fw(self, data: Tensor, params: dict | None) -> Tensor:
        if params is not None:
            return torch.flip(data, **params)
        else:
            return data

    def flip_bw(self, data: Tensor, params: dict | None) -> Tensor:
        if params is not None:
            return torch.flip(data, **params)
        else:
            return data
