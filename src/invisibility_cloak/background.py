"""The clean background plate and how to keep it matched to the live frame.

* :func:`median_background` merges frames of the empty room; the median removes
  anything that is only there for a moment (noise, flicker, a passing hand).
* :class:`BackgroundAligner` re-registers the plate to every frame with SIFT
  features from the frame border, so a slowly drifting camera or gimbal does
  not leave a ghost outline.
* :func:`match_exposure` maps the plate's colours to the current frame with a
  per-channel quantile curve, so auto exposure / white balance changes do not
  show up as a brighter or darker patch where the cloak was.
"""

from __future__ import annotations

from typing import Iterable, Optional

import cv2
import numpy as np


def median_background(frames: Iterable[np.ndarray]) -> np.ndarray:
    """Pixel-wise median of several frames of the empty scene."""
    stack = np.stack(list(frames))
    if stack.size == 0:
        raise ValueError("median_background needs at least one frame")
    return np.median(stack, axis=0).astype(np.uint8)


def border_mask(shape: tuple, side: float = 0.2, top: float = 0.15) -> np.ndarray:
    """Left/right strips and a top band: the parts least likely to hold the subject."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    sw, th = int(w * side), int(h * top)
    m[:, :sw] = 255
    m[:, w - sw :] = 255
    m[:th, :] = 255
    return m


class BackgroundAligner:
    """Warp the background plate onto each frame (similarity transform)."""

    def __init__(
        self,
        background: np.ndarray,
        n_features: int = 3000,
        smoothing: float = 0.4,
        min_inliers: int = 20,
        max_shift: float = 0.05,
        max_scale_change: float = 0.05,
        max_rotation_deg: float = 3.0,
    ) -> None:
        self.background = background
        self.region = border_mask(background.shape)
        self.smoothing = smoothing
        self.min_inliers = min_inliers
        self.max_shift = max_shift
        self.max_scale_change = max_scale_change
        self.max_rotation_deg = max_rotation_deg
        self._sift = cv2.SIFT_create(n_features)
        self._matcher = cv2.BFMatcher()
        gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
        self._kp, self._desc = self._sift.detectAndCompute(gray, self.region)
        self.transform = np.float32([[1, 0, 0], [0, 1, 0]])

    def plausible(self, affine: np.ndarray, size: tuple) -> bool:
        """Reject transforms a tripod or gimbal could not produce."""
        scale = float(np.hypot(affine[0, 0], affine[1, 0]))
        angle = float(np.degrees(np.arctan2(affine[1, 0], affine[0, 0])))
        shift = float(np.hypot(affine[0, 2], affine[1, 2]))
        return (
            abs(scale - 1) <= self.max_scale_change
            and abs(angle) <= self.max_rotation_deg
            and shift <= self.max_shift * max(size)
        )

    def estimate(self, frame: np.ndarray, exclude: Optional[np.ndarray] = None) -> np.ndarray:
        """Update and return the 2x3 transform from the plate to ``frame``.

        ``exclude`` (e.g. the cloak mask) marks pixels that must not be used.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        region = self.region
        if exclude is not None:
            region = region.copy()
            region[cv2.dilate(exclude, np.ones((15, 15), np.uint8)) > 0] = 0
        kp, desc = self._sift.detectAndCompute(gray, region)
        if desc is None or self._desc is None or len(kp) < 2:
            return self.transform
        pairs = self._matcher.knnMatch(self._desc, desc, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.7 * p[1].distance]
        if len(good) < self.min_inliers:
            return self.transform
        src = np.float32([self._kp[m.queryIdx].pt for m in good])
        dst = np.float32([kp[m.trainIdx].pt for m in good])
        affine, inliers = cv2.estimateAffinePartial2D(
            src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0
        )
        if (
            affine is not None
            and inliers is not None
            and inliers.sum() >= self.min_inliers
            and self.plausible(affine, frame.shape[:2])
        ):
            a = self.smoothing
            self.transform = ((1 - a) * affine + a * self.transform).astype(np.float32)
        return self.transform

    def __call__(self, frame: np.ndarray, exclude: Optional[np.ndarray] = None) -> np.ndarray:
        h, w = frame.shape[:2]
        return cv2.warpAffine(
            self.background,
            self.estimate(frame, exclude),
            (w, h),
            borderMode=cv2.BORDER_REPLICATE,
        )


def match_exposure(
    background: np.ndarray,
    frame: np.ndarray,
    region: np.ndarray,
    n_quantiles: int = 25,
    tolerance: float = 0.12,
) -> np.ndarray:
    """Recolour ``background`` so that, inside ``region``, it matches ``frame``.

    For each channel the quantiles of both images are paired into a look-up
    table. Pixels whose brightness ratio is far from the median ratio (people
    or objects that are in the frame but not in the plate) are ignored.
    """
    out = np.empty_like(background)
    sel = region > 0
    x = np.arange(256, dtype=np.float32)
    q = np.linspace(2, 98, n_quantiles)
    for c in range(3):
        a = background[..., c][sel].astype(np.float32)
        b = frame[..., c][sel].astype(np.float32)
        ok = (a > 20) & (a < 240)
        if ok.sum() < 100:
            out[..., c] = background[..., c]
            continue
        ratio = float(np.median(b[ok] / a[ok]))
        ok &= np.abs(b / np.maximum(a, 1) - ratio) < tolerance * ratio
        if ok.sum() < 100:
            lut = x * ratio
        else:
            xa, idx = np.unique(np.percentile(a[ok], q), return_index=True)
            xb = np.percentile(b[ok], q)[idx]
            lut = np.interp(x, xa, xb)
            lo, hi = x < xa[0], x > xa[-1]
            lut[lo] = x[lo] * xb[0] / max(xa[0], 1.0)
            lut[hi] = xb[-1] + (x[hi] - xa[-1]) * ratio
        out[..., c] = cv2.LUT(background[..., c], np.clip(lut, 0, 255).astype(np.uint8))
    return out
