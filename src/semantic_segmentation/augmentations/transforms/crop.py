import torch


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
