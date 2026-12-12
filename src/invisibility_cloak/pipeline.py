"""The cloak itself: mask the cloak, then show the background through it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, NamedTuple, Optional, Sequence

import cv2
import numpy as np

from .background import BackgroundAligner, border_mask, match_exposure
from .mask import HSVRange, RobustMaskConfig, basic_mask, robust_mask


def feather(mask: np.ndarray, sigma: float = 3.0) -> np.ndarray:
    """Soft alpha in [0, 1] (float32, HxWx1) from a hard 0/255 mask."""
    if sigma > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), sigma)
    return (mask.astype(np.float32) / 255.0)[..., None]


def composite(frame: np.ndarray, background: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """``background`` where alpha is 1, ``frame`` where it is 0."""
    out = background.astype(np.float32) * alpha + frame.astype(np.float32) * (1.0 - alpha)
    return out.astype(np.uint8)


class CloakResult(NamedTuple):
    image: np.ndarray
    mask: np.ndarray


@dataclass
class CloakSettings:
    ranges: Sequence[HSVRange]
    robust: bool = True  # hysteresis mask + skin protection (else classic mask)
    align: bool = False  # re-register the plate every frame (moving camera)
    match_exposure: bool = True  # follow auto exposure / white balance
    fill_holes: bool = True
    feather_sigma: float = 3.0
    mask_config: RobustMaskConfig = field(default_factory=RobustMaskConfig)


class Cloak:
    """Stateful per-frame processor.

    >>> cloak = Cloak(background, CloakSettings(ranges=PRESETS["blue"]))
    >>> result = cloak(frame)
    """

    def __init__(self, background: np.ndarray, settings: CloakSettings) -> None:
        self.settings = settings
        self.set_background(background)

    def set_background(self, background: np.ndarray) -> None:
        self.background = background
        self._region = border_mask(background.shape)
        self._aligner: Optional[BackgroundAligner] = None

    def mask(self, frame: np.ndarray) -> np.ndarray:
        s = self.settings
        if s.robust:
            return robust_mask(frame, s.ranges, s.mask_config, holes=s.fill_holes)
        return basic_mask(frame, s.ranges, holes=s.fill_holes)

    def plate_for(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """The background, aligned and colour-matched to ``frame``."""
        s = self.settings
        plate = self.background
        if s.align:
            if self._aligner is None:
                self._aligner = BackgroundAligner(self.background)
            plate = self._aligner(frame, exclude=mask)
        if s.match_exposure:
            region = self._region.copy()
            region[mask > 0] = 0
            plate = match_exposure(plate, frame, region)
        return plate

    def __call__(self, frame: np.ndarray) -> CloakResult:
        mask = self.mask(frame)
        plate = self.plate_for(frame, mask)
        image = composite(frame, plate, feather(mask, self.settings.feather_sigma))
        return CloakResult(image, mask)


def hsv_panels(frame: np.ndarray, scale: float = 1 / 3) -> np.ndarray:
    """H (colour-mapped), S and V side by side, for teaching / debugging."""
    h, s, v = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    hue = cv2.applyColorMap(cv2.convertScaleAbs(h, alpha=255 / 179), cv2.COLORMAP_HSV)
    size = (int(frame.shape[1] * scale), int(frame.shape[0] * scale))
    panels: List[np.ndarray] = []
    for img, name in zip(
        [hue, cv2.cvtColor(s, cv2.COLOR_GRAY2BGR), cv2.cvtColor(v, cv2.COLOR_GRAY2BGR)],
        "HSV",
        strict=True,
    ):
        img = cv2.resize(img, size)
        draw_label(img, name)
        panels.append(img)
    return np.hstack(panels)


def draw_label(img: np.ndarray, text: str, org: tuple = (30, 50)) -> None:
    """White text with a dark outline, readable on any background."""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 2, cv2.LINE_AA)
