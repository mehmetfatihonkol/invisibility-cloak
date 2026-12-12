"""Offline mode: apply the cloak to a recorded video.

A phone or gimbal recording is sharper than a webcam, but the camera drifts a
little and auto exposure changes when you walk into the frame. This mode turns
on everything the robust pipeline offers: plate alignment, exposure matching
and the hysteresis mask.
"""

from __future__ import annotations

import sys
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np

from .background import median_background
from .mask import PRESETS
from .pipeline import Cloak, CloakSettings


def iter_frames(
    path: str,
    start: float = 0.0,
    end: Optional[float] = None,
    step: int = 1,
    width: Optional[int] = None,
) -> Iterator[np.ndarray]:
    """Yield frames of ``path`` between ``start`` and ``end`` seconds."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {path}")
    cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (end is not None and cap.get(cv2.CAP_PROP_POS_MSEC) / 1000 > end):
                break
            if i % step == 0:
                if width and frame.shape[1] != width:
                    h = round(frame.shape[0] * width / frame.shape[1] / 2) * 2
                    frame = cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA)
                yield frame
            i += 1
    finally:
        cap.release()


def load_background(
    source: str, span: Tuple[float, float], width: Optional[int], samples: int = 40
) -> np.ndarray:
    """A plate from an image file, or the median of a span of a video."""
    image = cv2.imread(source)
    if image is not None:
        if width and image.shape[1] != width:
            h = round(image.shape[0] * width / image.shape[1] / 2) * 2
            image = cv2.resize(image, (width, h), interpolation=cv2.INTER_AREA)
        return image
    cap = cv2.VideoCapture(source)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    n = max(1, int((span[1] - span[0]) * fps))
    return median_background(iter_frames(source, span[0], span[1], max(1, n // samples), width))


def process(
    input_path: str,
    output_path: str,
    background: str,
    background_span: Tuple[float, float] = (0.0, 3.0),
    start: float = 0.0,
    end: Optional[float] = None,
    color: str = "blue",
    width: Optional[int] = 1080,
    compare: bool = False,
    align: bool = True,
    match_exposure: bool = True,
) -> None:
    plate = load_background(background, background_span, width)
    cloak = Cloak(
        plate,
        CloakSettings(
            ranges=PRESETS[color], robust=True, align=align, match_exposure=match_exposure
        ),
    )
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()

    writer: Optional[cv2.VideoWriter] = None
    for n, frame in enumerate(iter_frames(input_path, start, end, width=width), 1):
        image = cloak(frame).image
        if compare:
            image = np.hstack([frame, image])
        if writer is None:
            h, w = image.shape[:2]
            writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        writer.write(image)
        if n % 30 == 0:
            sys.stdout.write(f"\r{n} frames")
            sys.stdout.flush()
    if writer is None:
        raise SystemExit("No frames in the selected range.")
    writer.release()
    print(f"\nsaved {output_path}")
