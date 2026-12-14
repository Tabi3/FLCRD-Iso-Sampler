"""Geography-only pipeline. No city entities are generated."""

from .config import GeographyConfig
from .world import Geography

__all__ = ["Geography", "GeographyConfig"]
