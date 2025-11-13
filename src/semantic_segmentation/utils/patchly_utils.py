from collections.abc import Callable

from numpy.typing import ArrayLike
from patchly import Aggregator, GridSampler


def patchly_wrapper(_f, _x):
    _o = _f(_x.data)
    _x.data = _o
    return _x


def get_sampler(image, patch_size, chunk_size, overlap, spatial_first):
    spatial_size = image.shape[:2] if spatial_first else image.shape[-2:]
    step_size = (int(patch_size[0] * (1 - overlap)), int(patch_size[1] * (1 - overlap)))

    sampler = GridSampler(
        image=image,
        spatial_size=spatial_size,
        patch_size=patch_size,
        chunk_size=chunk_size,
        step_size=step_size,
        spatial_first=spatial_first,
    )
    return sampler


def get_aggregator(
    sampler: GridSampler,
    arr: ArrayLike,
    device: str,
    softmax_dim: int | None,
    chunk_postprocess_func: Callable | None = None,
    has_batch_dim: bool = False,
    spatial_first: bool = False,
    weights: str = "gaussian",
):
    def _func(x):
        if chunk_postprocess_func is not None:
            return patchly_wrapper(chunk_postprocess_func, x)
        return None

    aggregator = Aggregator(
        sampler=sampler,
        output=arr,
        spatial_first=spatial_first,
        device=device,
        weights=weights,
        has_batch_dim=has_batch_dim,
        softmax_dim=softmax_dim,
        chunk_postprocess_func=_func if softmax_dim is not None else None,
    )
    return aggregator
