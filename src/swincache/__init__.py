"""SwinCache: Window-granular activation caching for Swin Transformers."""

__version__ = "0.1.0"

from swincache.cache import WindowCache
from swincache.similarity import window_similarity, compute_window_delta
from swincache.swin_cached import CachedSwinTransformer

__all__ = [
    "WindowCache",
    "window_similarity",
    "compute_window_delta",
    "CachedSwinTransformer",
]

# Lazy import for Triton backend (requires triton + CUDA)
def __getattr__(name):
    if name == "TritonCachedSwinTransformer":
        from swincache.swin_cached_triton import TritonCachedSwinTransformer
        return TritonCachedSwinTransformer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
