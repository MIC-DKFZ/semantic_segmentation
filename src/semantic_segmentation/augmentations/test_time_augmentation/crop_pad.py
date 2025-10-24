import torch
import torch.nn.functional as F


def pad_tensor(x: torch.Tensor, pad_size: tuple[int, int], mode: str, value: int) -> torch.Tensor:
    """Pads a tensor to the specified size.

    Args:
        x (torch.Tensor): The input tensor to be padded.
        pad_size (Tuple[int, int]): The target size for padding as a tuple (height, width).
        mode (str): The padding mode to use. Default is "constant".
        value (int): The value to use for padding if mode is "constant". Default is 0.

    Returns:
        torch.Tensor: The padded tensor.

    Note:
        If the target pad size is smaller than or equal to the current size of the tensor,
        the original tensor is returned.
    """
    if pad_size[0] <= x.shape[-2] and pad_size[1] <= x.shape[-1]:
        return x
    pad_l = max((pad_size[0] - x.shape[-2]) // 2, 0)
    pad_r = max(pad_size[0] - x.shape[-2] - pad_l, 0)
    pad_t = max((pad_size[1] - x.shape[-1]) // 2, 0)
    pad_b = max(pad_size[1] - x.shape[-1] - pad_t, 0)
    return F.pad(x, pad=(pad_t, pad_b, pad_l, pad_r), mode=mode, value=value)


def crop_tensor(x: torch.Tensor, crop_size: tuple[int, int]) -> torch.Tensor:
    """Crops a tensor to the specified size.

    Args:
        x (torch.Tensor): The input tensor to be cropped.
        crop_size (Tuple[int, int]): The target size for cropping as a tuple (height, width).

    Returns:
        torch.Tensor: The cropped tensor.

    Note:
        If the target crop size is equal to the current size of the tensor, the original tensor is returned.
    """
    if crop_size[0] == x.shape[-2] and crop_size[1] == x.shape[-1]:
        return x
    else:
        pad_l = max((x.shape[-2] - crop_size[0]) // 2, 0)
        pad_r = max(x.shape[-2] - crop_size[0] - pad_l, 0)
        pad_t = max((x.shape[-1] - crop_size[1]) // 2, 0)
        pad_b = max(x.shape[-1] - crop_size[1] - pad_t, 0)
        crop_l = pad_l
        crop_r = max(x.shape[-2], crop_size[0]) - pad_r
        crop_t = pad_t
        crop_b = max(x.shape[-1], crop_size[1]) - pad_b
        return x[..., crop_l:crop_r, crop_t:crop_b]
