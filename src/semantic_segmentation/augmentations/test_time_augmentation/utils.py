from typing import Any, Union

import torch
from numpy import ndarray
from torch import Tensor


def identity_f(x: Any, *arg, **kwargs) -> Any:
    """A function that returns its input without any changes.

    Args:
        x (Any): An input value of any type.

    Returns:
        Any: The same value as the input, unchanged.
    """
    return x


def numpy_to_tensor(x: ndarray) -> Tensor:
    """Convert a NumPy array to a PyTorch tensor with appropriate axis ordering. For single images
    (HWC -> CHW) and for batches of images (NHWC -> NCHW).

    Args:
        data (np.ndarray): Input NumPy array.

    Returns:
        torch.Tensor: Converted PyTorch tensor.
    """
    if x.ndim == 3:
        # Single image in HWC format
        return torch.from_numpy(x).permute(2, 0, 1)
    elif x.ndim == 4:
        # Batch of images in NHWC format
        return torch.from_numpy(x).permute(0, 3, 1, 2)
    else:
        raise ValueError(f"Unsupported numpy array shape: {x.shape}")


def aggregate_prediction(
    pred_1: Union[Tensor, list[Tensor]], pred_2: Union[Tensor, list[Tensor]]
) -> Union[Tensor, list[Tensor]]:
    """Aggregates two predictions by summing them. They have to be in the same format (both Tensor
    or both List[Tensor]).

    Args:
        pred_1 (Union[torch.Tensor, List[torch.Tensor]]): The first prediction, either a tensor or a list of tensors. Can be None.
        pred_2 (Union[torch.Tensor, List[torch.Tensor]]): The second prediction, either a tensor or a list of tensors. Can be None.

    Returns:
        Union[torch.Tensor, List[torch.Tensor]]: The aggregated prediction, which is the sum of `pred_1` and `pred_2`.
        If one of the predictions is None, the other prediction is returned as is.

    Raises:
        ValueError: If both predictions are None.
    """
    if pred_1 is None:
        return pred_2
    elif pred_2 is None:
        return pred_1
    else:
        if isinstance(pred_1, torch.Tensor) and isinstance(pred_2, torch.Tensor):
            return pred_1 + pred_2
        else:
            return [p1 + p2 for p1, p2 in zip(pred_1, pred_2, strict=False)]


def reduce_prediction(
    pred: Union[torch.Tensor, list[torch.Tensor]], number: int
) -> Union[torch.Tensor, list[torch.Tensor]]:
    """Reduces a prediction by dividing it by a specified number.

    Args:
        pred (Union[torch.Tensor, List[torch.Tensor]]): The prediction to be reduced, either a tensor or a list of tensors.
        number (int): The number by which to divide the prediction.

    Returns:
        Union[torch.Tensor, List[torch.Tensor]]: The reduced prediction, which is the original prediction divided by the specified number.
    """
    if isinstance(pred, list):
        return [p / number for p in pred]
    elif isinstance(pred, torch.Tensor):
        return pred / number
    else:
        raise ValueError(f"Unsupported type for reduce_prediction: {type(pred)}")


def stack_list(x: list[torch.Tensor]) -> torch.Tensor:
    """Attempts to stack a list of tensors along a new dimension at the beginning (dim=0). All
    tensors in the list must have the same shape for stacking to be successful.

    Args:
        x (List[torch.Tensor]): A list of tensors to be stacked. Each tensor must have the same shape.

    Returns:
        torch.Tensor: A new tensor with an additional dimension representing the stack of input tensors.

    Raises:
        ValueError: If the tensors in the list do not have the same shape, indicating that they cannot be stacked directly.
    """
    try:
        return torch.stack(x, dim=0)
    except RuntimeError as e:
        raise ValueError(
            "Not all tensors in the list have the same shape. Use tta.resize or tta.pad_size"
        ) from e


def unstack_tensor(x: torch.Tensor) -> list[torch.Tensor]:
    """Splits a tensor into a list of tensors, each representing a slice along the first dimension.

    Args:
        x (torch.Tensor): The input tensor to be split into slices.

    Returns:
        List[torch.Tensor]: A list of tensors, where each tensor is a slice of the input tensor along its first dimension.
    """
    # return [xi for xi in x]
    return list(x)
