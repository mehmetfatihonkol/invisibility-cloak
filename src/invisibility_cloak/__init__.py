"""Harry Potter's invisibility cloak with Python, OpenCV and NumPy."""

from .background import BackgroundAligner, match_exposure, median_background
from .mask import PRESETS, RobustMaskConfig, basic_mask, robust_mask
from .pipeline import Cloak, CloakResult, CloakSettings, composite, feather

__all__ = [
    "PRESETS",
    "BackgroundAligner",
    "Cloak",
    "CloakResult",
    "CloakSettings",
    "RobustMaskConfig",
    "basic_mask",
    "composite",
    "feather",
    "match_exposure",
    "median_background",
    "robust_mask",
]
__version__ = "1.0.0"
