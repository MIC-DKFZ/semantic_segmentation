from semantic_segmentation.task import SemanticSegmentationTorchManager  # noqa: F401
from semantic_segmentation.utils.hydra_resolver import register_resolvers

register_resolvers()

try:
    from ._version import version as __version__
except ImportError:
    __version__ = "unknown"


__all__ = ()
