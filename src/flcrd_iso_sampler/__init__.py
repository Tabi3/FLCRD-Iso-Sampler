"""Sample forest raster locations and grow connected random patches."""

from .sampling import SamplingResult, sample_patches
from .raster import sample_raster

__all__ = ["SamplingResult", "sample_patches", "sample_raster"]
