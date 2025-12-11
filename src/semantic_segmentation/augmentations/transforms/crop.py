import torch
import torch.nn.functional as F


def pad_tensor(
    x: torch.Tensor, pad_t: int, pad_b: int, pad_l: int, pad_r: int, mode: str, value: int
) -> torch.Tensor:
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
    if mode != "constant" and (
        pad_t >= x.shape[-2] or pad_b >= x.shape[-2] or pad_l >= x.shape[-1] or pad_r >= x.shape[-1]
    ):
        # Padding with reflect is limited to pad size being smaller than image size, so if pad size if larger
        # we pad with e.g. reflect as large as possible and make a constant crop for the rest
        # print("PAD", x.shape, pad_t, pad_b, pad_l, pad_r)
        tmp_t = min(x.shape[-2] - 1, pad_t)
        tmp_b = min(x.shape[-2] - 1, pad_b)
        tmp_l = min(x.shape[-1] - 1, pad_l)
        tmp_r = min(x.shape[-1] - 1, pad_r)
        # print("Temp", x.shape, tmp_t, tmp_b, tmp_l, tmp_r)
        x = F.pad(x, pad=(tmp_l, tmp_r, tmp_t, tmp_b), mode=mode, value=value)

        rest_t = pad_t - tmp_t
        rest_b = pad_b - tmp_b
        rest_l = pad_l - tmp_l
        rest_r = pad_r - tmp_r

        return F.pad(x, pad=(rest_l, rest_r, rest_t, rest_b), mode="constant", value=value)

    else:
        # if pad_size[0] <= x.shape[-2] and pad_size[1] <= x.shape[-1]:
        #     return x
        # pad_l = max((pad_size[0] - x.shape[-2]) // 2, 0)
        # pad_r = max(pad_size[0] - x.shape[-2] - pad_l, 0)
        # pad_t = max((pad_size[1] - x.shape[-1]) // 2, 0)
        # pad_b = max(pad_size[1] - x.shape[-1] - pad_t, 0)
        return F.pad(x, pad=(pad_l, pad_r, pad_t, pad_b), mode=mode, value=value)


def crop_tensor(x: torch.Tensor, x_min: int, y_min: int, x_max: int, y_max: int) -> torch.Tensor:
    """
    Crop a 2D, 3D, or 4D tensor using pixel coordinates.

    Supports the following tensor shapes:
        - (H, W): single 2D image
        - (C, H, W): multi-channel image
        - (B, C, H, W): batch of multi-channel images

    Args:
        x (torch.Tensor): Input tensor to crop.
        x_min (int): Minimum x-coordinate (left).
        y_min (int): Minimum y-coordinate (top).
        x_max (int): Maximum x-coordinate (right).
        y_max (int): Maximum y-coordinate (bottom).

    Returns:
        torch.Tensor: Cropped tensor with the same number of dimensions as the input.

    Raises:
        ValueError: If the tensor dimensionality is not 2D, 3D, or 4D.
    """
    if x.ndim == 2:
        # (H, W)
        return x[y_min:y_max, x_min:x_max]

    elif x.ndim == 3:
        # (C, H, W)
        return x[:, y_min:y_max, x_min:x_max]

    elif x.ndim == 4:
        # (B, C, H, W)
        return x[:, :, y_min:y_max, x_min:x_max]

    else:
        raise ValueError(f"Unsupported tensor shape {x.shape}")
