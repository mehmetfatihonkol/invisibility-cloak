"""Cloak segmentation: find the pixels that belong to the cloak.

Two strategies are provided:

* :func:`basic_mask` - the classic tutorial approach: one HSV threshold,
  morphological clean-up and optional hole filling.
* :func:`robust_mask` - a hysteresis threshold (a strict "core" range grown
  into a looser range), skin protection and hole filling. It keeps glare
  stripes and wrinkles inside the cloak, while dark clothes in a similar hue
  and fingers holding the cloak stay visible.

All HSV values use OpenCV units: H 0-179, S 0-255, V 0-255.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np

HSV = Tuple[int, int, int]
HSVRange = Tuple[HSV, HSV]

PRESETS: Dict[str, List[HSVRange]] = {
    "green": [((45, 100, 70), (85, 255, 255))],
    "blue": [((100, 80, 40), (130, 255, 255))],
    # red wraps around hue 0, so it needs two ranges
    "red": [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (179, 255, 255))],
}


def _ellipse(size: int) -> np.ndarray:
    size = max(1, int(size))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def hsv_threshold(hsv: np.ndarray, ranges: Sequence[HSVRange]) -> np.ndarray:
    """Union of ``cv2.inRange`` over several HSV ranges (uint8, 0 or 255)."""
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, np.array(lower, np.uint8), np.array(upper, np.uint8))
    return mask


def _bridge_borders(mask: np.ndarray, max_gap: float = 0.3) -> np.ndarray:
    """Close short gaps along the image edges.

    A hole that touches the frame edge (glare on a cloak that leaves the
    frame) has no closed outline, so contour filling would miss it. Bridging
    gaps of at most ``max_gap`` of the edge length closes those outlines.
    """
    out = mask.copy()
    for line in (out[0, :], out[-1, :], out[:, 0], out[:, -1]):  # views into ``out``
        on = np.flatnonzero(line)
        if len(on) < 2:
            continue
        for a, b in zip(on[:-1], on[1:], strict=True):
            if 1 < b - a <= max_gap * len(line):
                line[a:b] = 255
    return out


def fill_holes(mask: np.ndarray, min_area: int = 3000) -> np.ndarray:
    """Fill everything inside each outer contour larger than ``min_area``."""
    contours, _ = cv2.findContours(
        _bridge_borders(mask), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    filled = np.zeros_like(mask)
    big = [c for c in contours if cv2.contourArea(c) > min_area]
    cv2.drawContours(filled, big, -1, 255, cv2.FILLED)
    return filled


def basic_mask(frame: np.ndarray, ranges: Sequence[HSVRange], holes: bool = True) -> np.ndarray:
    """Classic single-threshold mask: white = cloak, black = everything else."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = hsv_threshold(hsv, ranges)
    small = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8), iterations=2)
    if holes:
        mask = fill_holes(mask)
    return cv2.dilate(mask, small, iterations=3)


@dataclass
class RobustMaskConfig:
    """Tuning knobs for :func:`robust_mask`."""

    core_s_min: int = 80  # the core must be clearly saturated ...
    core_v_min: int = 90  # ... and bright, so dark clothes never seed the mask
    loose_hue_margin: int = 20  # how far glare / shadow may drift in hue
    loose_s_min: int = 28
    loose_v_min: int = 75
    grow_px: int = 20  # loose pixels are only accepted this close to the core
    min_area: int = 2500  # smaller core blobs are treated as noise
    close_px: int = 21
    dilate_px: int = 9
    protect_skin: bool = True
    reference_width: int = 1080  # pixel sizes above are for a 1080 px wide frame


def skin_mask(frame: np.ndarray) -> np.ndarray:
    """Rough skin detector in YCrCb space (uint8, 0 or 255)."""
    ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    skin = cv2.inRange(ycc, np.array((60, 136, 80), np.uint8), np.array((255, 180, 128), np.uint8))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return cv2.dilate(skin, np.ones((5, 5), np.uint8))


def _core_ranges(ranges: Sequence[HSVRange], cfg: RobustMaskConfig) -> List[HSVRange]:
    return [
        ((lo[0], max(lo[1], cfg.core_s_min), max(lo[2], cfg.core_v_min)), hi) for lo, hi in ranges
    ]


def _loose_ranges(ranges: Sequence[HSVRange], cfg: RobustMaskConfig) -> List[HSVRange]:
    m = cfg.loose_hue_margin
    return [
        (
            (max(0, lo[0] - m), cfg.loose_s_min, cfg.loose_v_min),
            (min(179, hi[0] + m), 255, 255),
        )
        for lo, hi in ranges
    ]


def robust_mask(
    frame: np.ndarray,
    ranges: Sequence[HSVRange],
    cfg: RobustMaskConfig | None = None,
    holes: bool = True,
) -> np.ndarray:
    """Hysteresis HSV mask with hole filling and skin protection."""
    cfg = cfg or RobustMaskConfig()
    k = frame.shape[1] / cfg.reference_width  # pixel sizes scale with resolution
    px = lambda v: max(1, round(v * k))  # noqa: E731
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # 1) strict core: only large, clearly coloured blobs
    core = hsv_threshold(hsv, _core_ranges(ranges, cfg))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] > cfg.min_area * k * k
    core = keep[labels].astype(np.uint8) * 255

    # 2) grow into the loose range (glare, shade), but only components that
    #    touch the core and only near it
    loose = hsv_threshold(hsv, _loose_ranges(ranges, cfg)) | core
    n, labels, _, _ = cv2.connectedComponentsWithStats(loose, connectivity=8)
    touching = np.zeros(n, bool)
    touching[np.unique(labels[core > 0])] = True
    touching[0] = False
    near = cv2.dilate(core, _ellipse(2 * px(cfg.grow_px) + 1)) > 0
    mask = (touching[labels] & near).astype(np.uint8) * 255

    # 3) one solid piece: close gaps, fill the outline
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _ellipse(px(cfg.close_px)))
    if holes:
        mask = fill_holes(mask, min_area=int(cfg.min_area * k * k))

    # 4) never erase skin (fingers holding the cloak, the face behind it)
    if cfg.protect_skin:
        mask[(skin_mask(frame) > 0) & (core == 0)] = 0

    return cv2.dilate(mask, _ellipse(px(cfg.dilate_px)))
