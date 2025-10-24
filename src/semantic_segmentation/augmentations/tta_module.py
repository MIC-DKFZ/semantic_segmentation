import warnings
from collections.abc import Callable
from typing import Any, Union

import numpy as np
import torch
from torch import Tensor

from semantic_segmentation.augmentations.test_time_augmentation.crop_pad import (
    crop_tensor,
    pad_tensor,
)
from semantic_segmentation.augmentations.test_time_augmentation.resize import resize_tensor
from semantic_segmentation.augmentations.test_time_augmentation.scale import scale_tensor
from semantic_segmentation.augmentations.test_time_augmentation.utils import (
    aggregate_prediction,
    identity_f,
    reduce_prediction,
    stack_list,
    unstack_tensor,
)


def is_torch(x: Tensor) -> bool:
    if isinstance(x, Tensor):
        return True
    if isinstance(x, list):
        # return all([isinstance(xi, Tensor) for xi in x])
        return all(isinstance(xi, Tensor) for xi in x)
    else:
        raise TypeError(f"Unsupported type for is_torch: {type(x)}")


def call_function(
    func: Callable,
    x: Union[Tensor, list[Tensor]],
    params: dict[str, Any] | list[dict[str, Any]],
) -> Union[Tensor, list[Tensor]]:
    if isinstance(x, list) and isinstance(params, list):
        return [func(xi, **pi) for xi, pi in zip(x, params, strict=False)]
    elif isinstance(x, list) and isinstance(params, dict):
        return [func(xi, **params) for xi in x]
    else:
        assert isinstance(params, dict)
        return func(x, **params)


class TTAModule:
    """Correct order to perform TTA.

    - totensor: Union(Tensor,list[Tensor],ndarray,list[ndarray]) -> Union(Tensor,list[Tensor])
    - resize: Union(Tensor,list[Tensor]) -> Union(Tensor,list[Tensor])
    - scale: Union(Tensor,list[Tensor]) -> Union(Tensor,list[Tensor]
    - pad: Union(Tensor,list[Tensor]) -> Union(Tensor,list[Tensor])
    - ensuer_equal_size: Union(Tensor,list[Tensor]) -> Union(Tensor,list[Tensor])
    - stack_if_needed:  Union(Tensor,list[Tensor]) -> Tensor
    - normalize: Tensor -> Tensor
    - flip: Tensor -> Tensor
    """

    def aggregate_prediction(self, *args, **kwargs) -> Union[Tensor, list[Tensor]]:
        """Forward to a function to aggregate predictions."""
        return aggregate_prediction(*args, **kwargs)

    def reduce_prediction(self, *args, **kwargs) -> Union[Tensor, list[Tensor]]:
        """Forward to a function to reduce predictions."""
        return reduce_prediction(*args, **kwargs)

    def get_flip_config(self, axis: tuple[int, ...]) -> tuple[Callable, Callable]:
        """Generates configuration for forward and backward flipping operations on a tensor.

        This function returns two functions configured to flip tensors along specified axes.
        If no axis is provided, or an empty tuple is given, identity functions are returned
        that do not alter the tensor.

        Args:
            axis ([tuple[int, ...]]): A tuple specifying the axes along which to flip
                the tensor. Can be `None` or an empty tuple, in which case no flipping is performed.

        Returns:
            tuple[Callable[[torch.Tensor], torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]:
                A tuple containing two functions. The first function flips a tensor along the specified
                axes for the forward operation, and the second function is intended for the backward
                operation, flipping the tensor back (which, for flipping, is essentially the same operation).
        """
        if axis is None or axis == ():
            return identity_f, identity_f

        param_fwd = {"dims": axis}
        param_bwd = {"dims": axis}

        def func_fwd(x: Tensor) -> Tensor:
            return torch.flip(x, **param_fwd)

        def func_bwd(x: Tensor) -> Tensor:
            return torch.flip(x, **param_bwd)

        return func_fwd, func_bwd

    def get_stack_config(self, img: Union[Tensor, list[Tensor]]) -> tuple[Callable, Callable]:
        """Returns functions for stacking and unstacking tensors based on the type of the input.

        Args:
            img (Union[torch.Tensor, list[torch.Tensor]]): The input image or list of images. If the input is a list of tensors,
            functions for stacking and unstacking are returned. Otherwise, identity functions are returned.

        Returns:
            tuple[Callable, Callable]:
            A tuple containing two functions:
                - stack_func: A function for stacking a list of tensors into a single tensor.
                - unstack_func: A function for unstacking a tensor into a list of tensors.
        """
        if isinstance(img, list):
            return stack_list, unstack_tensor
        else:
            return identity_f, identity_f

    def get_pad_config(
        self,
        img: Union[Tensor, list[Tensor]],
        pad_size: tuple[int, int],
        mode: str = "constant",
        value: int = 0,
    ) -> tuple[Callable, Callable]:
        """Determines the appropriate padding configuration for an input image or list of images
        based on the specified padding size.

        Args:
            img (Union[torch.Tensor, list[torch.Tensor]]): Input image(s) to be padded. Can be a single torch.Tensor or a list of torch.Tensors.
            pad_size (tuple[int, int]): Size of the image after Padding. If None, the identity function is returned for both operations, meaning no padding will be applied.

        Returns:
            A tuple of two functions (forward_pad_func, backward_crop_func) for the forward padding and backward cropping operations, respectively.
            Each function accepts and returns the same type as the input `img` (either a single tensor or a list of tensors).

        Note:
            The backward function effectively reverses the padding operation, cropping the tensor back to its original size.
        """

        if pad_size is None:
            return identity_f, identity_f

        params_fwd: dict[str, Any] | list[dict[str, Any]]
        params_bwd: dict[str, Any] | list[dict[str, Any]]
        if isinstance(img, Tensor):
            img_size = img.shape
            pad_size = (max(pad_size[0], img_size[-2]), max(pad_size[1], img_size[-1]))
            params_fwd = {"pad_size": pad_size, "mode": mode, "value": value}
            params_bwd = {"crop_size": (img_size[-2], img_size[-1])}

        elif isinstance(img, list):
            img_sizes = [im.shape for im in img]
            pad_sizes = [
                (max(pad_size[0], im_size[-2]), max(pad_size[1], im_size[-1]))
                for im_size in img_sizes
            ]
            params_fwd = [
                {"pad_size": pad_size, "mode": mode, "value": value} for pad_size in pad_sizes
            ]
            params_bwd = [{"crop_size": (img_size[-2], img_size[-1])} for img_size in img_sizes]

        else:
            raise TypeError("Input must be a torch.Tensor or a list of torch.Tensor")

        def func_fwd(x: Union[Tensor, list[Tensor]]) -> Union[Tensor, list[Tensor]]:
            return call_function(pad_tensor, x, params_fwd)

        def func_bwd(x: Union[Tensor, list[Tensor]]) -> Union[Tensor, list[Tensor]]:
            return call_function(crop_tensor, x, params_bwd)

        return func_fwd, func_bwd

    def get_resize_config(
        self,
        img: Union[Tensor, list[Tensor]],
        resize_size: tuple[int, int],
        mode: str = "bilinear",
        align_corners: bool = True,
    ) -> tuple[Callable, Callable]:
        """Determines the appropriate resize configuration for an input image or list of images
        based on the specified resize dimensions.

        This function returns a pair of functions (forward_resize_func, backward_resize_func) that, when called, will resize the input
        image(s) to the specified dimensions and then resize them back to their original dimensions.

        Args:
            img (Union[torch.Tensor, list[torch.Tensor]]): Input image(BS, C, H, W) or list of images (each (C, H, W)) to be resized.
            resize_size (tuple[int, int]): Target size for resizing as a tuple (height, width). If None, the identity functions are returned.
            mode (str): The interpolation mode to use for resizing. Default is "bilinear".
            align_corners (bool): Whether to align the corners of the images during resizing. Default is True.

        Returns:
            tuple[Callable[..., Union[torch.Tensor, list[torch.Tensor]]], Callable[..., Union[torch.Tensor, list[torch.Tensor]]]]:
            A tuple containing two functions. The first function resizes the input image(s) to the target size,
            and the second function resizes them back to their original size(s).

        Note:
            If `resize` is None, the identity function is returned for both the forward and backward operations,
            meaning that no resizing will take place.
        """

        if resize_size is None:
            return identity_f, identity_f

        params_fwd: dict[str, Any] | list[dict[str, Any]]
        params_bwd: dict[str, Any] | list[dict[str, Any]]
        if isinstance(img, Tensor):
            img_size = img.shape
            params_fwd = {"size": resize_size, "mode": mode, "align_corners": align_corners}
            params_bwd = {
                "size": (img_size[-2], img_size[-1]),
                "mode": mode,
                "align_corners": align_corners,
            }

        elif isinstance(img, list):
            img_sizes = [im.shape for im in img]
            params_fwd = {"size": resize_size, "mode": mode, "align_corners": align_corners}
            params_bwd = [
                {"size": (img_size[-2], img_size[-1]), "mode": mode, "align_corners": align_corners}
                for img_size in img_sizes
            ]

        else:
            raise TypeError("Input must be a torch.Tensor or a list of torch.Tensor")

        def func_fwd(x: Union[Tensor, list[Tensor]]) -> Union[Tensor, list[Tensor]]:
            return call_function(resize_tensor, x, params_fwd)

        def func_bwd(x: Union[Tensor, list[Tensor]]) -> Union[Tensor, list[Tensor]]:
            return call_function(resize_tensor, x, params_bwd)

        return func_fwd, func_bwd

    def get_scale_config(
        self,
        img: Tensor,
        scale_factor: float,
        mode: str = "bilinear",
        align_corners: bool = True,
    ) -> tuple[Callable, Callable]:
        """Determines the appropriate scaling configuration for an input image based on the specified scale factor.

        Args:
            img (torch.Tensor): Input image(s) to be scaled. Can be a single torch.Tensor or a list of torch.Tensors.
            scale (float): Scaling factor. If None, the identity function is returned for both operations, meaning no scaling will be applied.
            mode (str, optional): The interpolation mode to use for scaling. Defaults to "bilinear".
            align_corners (bool, optional): If set to True, the corner pixels of the input and output tensors are aligned, preserving the values at those pixels. Defaults to True.

        Returns:
            A tuple of two functions (forward_scale_func, backward_scale_func) for the forward and backward scaling operations, respectively.
            Each function accepts and returns the same type as the input `img` (either a single tensor or a list of tensors).
        """

        if scale_factor is None or scale_factor == 1:
            return identity_f, identity_f

        params_fwd = {"scale_factor": scale_factor, "mode": mode, "align_corners": align_corners}

        img_size = img.shape
        params_bwd = {
            "size": (img_size[-2], img_size[-1]),
            "mode": mode,
            "align_corners": align_corners,
        }

        def func_fwd(x: Union[Tensor, list[Tensor]]) -> Union[Tensor, list[Tensor]]:
            return call_function(scale_tensor, x, params_fwd)

        def func_bwd(x: Union[Tensor, list[Tensor]]) -> Union[Tensor, list[Tensor]]:
            return call_function(resize_tensor, x, params_bwd)

        return func_fwd, func_bwd

    def get_equalsize_config(
        self,
        img: Union[Tensor, list[Tensor]],
        mode: str = "constant",
        value: int = 0,
    ) -> tuple[Callable, Callable]:
        """Configures functions for padding and cropping images to ensure they have the same size.

        Args:
            img (Union[torch.Tensor, list[torch.Tensor]]): Input image (BS, C, H, W) or list of images (each (C, H, W)) to be processed.
            mode (str): The padding mode to use. Default is "constant".
            value (int): The value to use for padding if mode is "constant". Default is 0.

        Returns:
            tuple[Callable[[Union[Tensor, list[Tensor]]], Union[Tensor, list[Tensor]]], Callable[[Union[Tensor, list[Tensor]]], Union[Tensor, list[Tensor]]]]:
            A tuple containing two functions:
                - The first function pads the input image(s) to ensure they have the same size.
                - The second function crops the input image(s) back to their original sizes.

        Note:
            If all images are already the same size, the identity function is returned for both the forward and backward operations.
        """
        if isinstance(img, Tensor):
            return identity_f, identity_f
        elif isinstance(img, list):
            img_sizes = np.array([im.shape for im in img])
            if min(img_sizes[:, -1]) == max(img_sizes[:, -1]) and min(img_sizes[:, -2]) == max(
                img_sizes[:, -2]
            ):
                return identity_f, identity_f
            else:
                warnings.warn(
                    "Images have different shapes, padding is done to get same sized"
                    f" images:{img_sizes}",
                    stacklevel=2,
                )
                pad_size = (max(img_sizes[:, -2]), max(img_sizes[:, -1]))
                params_fwd = {"pad_size": pad_size, "mode": mode, "value": value}

                params_bwd = [{"crop_size": (img_size[-2], img_size[-1])} for img_size in img_sizes]

        else:
            raise TypeError("Input must be a torch.Tensor or a list of torch.Tensor")

        def func_fwd(x: Union[Tensor, list[Tensor]]) -> Union[Tensor, list[Tensor]]:
            return call_function(pad_tensor, x, params_fwd)

        def func_bwd(x: Union[Tensor, list[Tensor]]) -> Union[Tensor, list[Tensor]]:
            return call_function(crop_tensor, x, params_bwd)

        return func_fwd, func_bwd
