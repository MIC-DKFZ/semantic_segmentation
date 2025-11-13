import torch
import torch.nn.functional as F


def resize_tensor(x: torch.Tensor, size: tuple[int, int], align_corners: bool = True):
    """Resizes an input tensor to the specified size using interpolation.

    This function checks if the input tensor already matches the target size. If so, the original tensor is returned
    without any modification. If the sizes differ, the tensor is resized using the specified interpolation mode and
    corner alignment setting.

    Args:
        x (Tensor): The input tensor to be resized. Expected shape is (B, C, H, W), where
                    C is the number of channels, H is the height, W is the width, and B is the batch size.
        size (Tuple[int, int]): The target size as (height, width) to which the tensor will be resized.
        align_corners (bool, optional): If set to True, the corner pixels of the input and output tensors are aligned,
                                        preserving the values at those pixels. This option is useful when the desired
                                        output size is different from the input size. Default is True.

    Returns:
        Tensor: The resized tensor with the specified size. The output shape is
                (B, C, new_H, new_W), matching the input tensor's format.
    """
    if size[0] == x.shape[-2] and size[1] == x.shape[-1]:
        return x
    args: dict[str, object] = {
        "size": size,
        "mode": "bilinear" if torch.is_floating_point(x) else "nearest",
    }
    if args["mode"] != "nearest":
        args["align_corners"] = align_corners

    if x.ndim == 2:
        # (H, W)
        return F.interpolate(x.unsqueeze(0).unsqueeze(0), **args).squeeze(0).squeeze(0)
    elif x.ndim == 3:
        # (C, H, W)
        return F.interpolate(x.unsqueeze(0), **args).squeeze(0)
    elif x.ndim == 4:
        # (B, C, H, W)
        return F.interpolate(x, **args)
    else:
        raise ValueError(f"Unsupported tensor shape {x.shape}")
