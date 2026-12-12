"""Real-time webcam cloak.

Keys (click the video window first):
  b  recapture the background (step out of the frame first)
  m  show / hide the mask window
  t  open HSV sliders to fine-tune the cloak colour
  c  cycle the cloak colour (green -> blue -> red)
  v  switch between the robust and the basic mask
  f  toggle hole filling
  h  show the H, S and V channels side by side
  r  start / stop recording to output/
  s  save a screenshot to output/
  q  quit
"""

from __future__ import annotations

import os
import time
from typing import List, Optional

import cv2
import numpy as np

from .background import median_background
from .mask import PRESETS, HSVRange
from .pipeline import Cloak, CloakSettings, draw_label, hsv_panels

WINDOW = "Invisibility Cloak"
SLIDERS = ["H min", "H max", "S min", "S max", "V min", "V max"]


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Try --camera 1")
    return cap


def read_frame(cap: cv2.VideoCapture) -> np.ndarray:
    ok, frame = cap.read()
    if not ok:
        raise SystemExit("Could not read a frame from the camera.")
    return cv2.flip(frame, 1)  # mirror view, like a front camera


def lock_camera(cap: cv2.VideoCapture) -> None:
    """Freeze auto exposure / white balance (not every driver supports it)."""
    exposure = cap.get(cv2.CAP_PROP_EXPOSURE)
    wb = cap.get(cv2.CAP_PROP_WB_TEMPERATURE)
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # 0.25 = manual on DirectShow (Windows)
    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
    if wb > 0:
        cap.set(cv2.CAP_PROP_WB_TEMPERATURE, wb)
    print(f"camera locked (exposure={exposure}, white balance={wb})")


def capture_background(cap: cv2.VideoCapture, n_frames: int = 60, countdown: int = 3) -> np.ndarray:
    """Count down, then merge ``n_frames`` of the empty room with a median."""
    end = time.time() + countdown
    while time.time() < end:
        frame = read_frame(cap)
        draw_label(frame, f"Step out of the frame... {int(end - time.time()) + 1}")
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(1)
    frames: List[np.ndarray] = []
    for i in range(n_frames):
        frame = read_frame(cap)
        frames.append(frame)
        preview = frame.copy()
        draw_label(preview, f"Capturing background {i + 1}/{n_frames}")
        cv2.imshow(WINDOW, preview)
        cv2.waitKey(1)
    return median_background(frames)


def open_sliders(ranges: List[HSVRange]) -> None:
    lo, hi = ranges[0]
    cv2.namedWindow("HSV")
    cv2.resizeWindow("HSV", 400, 280)
    values = [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2]]
    for name, val, top in zip(SLIDERS, values, [179, 179, 255, 255, 255, 255], strict=True):
        cv2.createTrackbar(name, "HSV", int(val), top, lambda _: None)


def read_sliders() -> List[HSVRange]:
    v = [cv2.getTrackbarPos(n, "HSV") for n in SLIDERS]
    return [((v[0], v[2], v[4]), (v[1], v[3], v[5]))]


def run(
    color: str = "blue",
    camera: int = 0,
    width: int = 1280,
    height: int = 720,
    lock: bool = False,
    robust: bool = True,
    align: bool = False,
    out_dir: str = "output",
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cap = open_camera(camera, width, height)
    for _ in range(30):  # let auto exposure / white balance settle
        read_frame(cap)
    if lock:
        lock_camera(cap)

    settings = CloakSettings(ranges=PRESETS[color], robust=robust, align=align)
    cloak = Cloak(capture_background(cap), settings)
    show_mask = show_hsv = sliders = False
    writer: Optional[cv2.VideoWriter] = None
    print(f"cloak colour: {color} | click the video window, then use the keys: b m t c v f h r s q")

    while True:
        frame = read_frame(cap)
        if sliders:
            settings.ranges = read_sliders()
        image, mask = cloak(frame)

        if writer is not None:
            writer.write(image)
            image = image.copy()
            cv2.circle(image, (image.shape[1] - 40, 40), 12, (0, 0, 255), -1)
        cv2.imshow(WINDOW, image)
        if show_mask:
            cv2.imshow("Mask", mask)
        if show_hsv:
            cv2.imshow("HSV channels", hsv_panels(frame))

        key = cv2.waitKey(1) & 0xFF
        if ord("A") <= key <= ord("Z"):  # works with Caps Lock on too
            key += 32
        if key == ord("q"):
            break
        if key == ord("b"):
            cloak.set_background(capture_background(cap))
        elif key == ord("m"):
            show_mask = not show_mask
            if not show_mask:
                cv2.destroyWindow("Mask")
        elif key == ord("t") and not sliders:
            open_sliders(list(settings.ranges))
            sliders = True
        elif key == ord("c") and not sliders:
            names = list(PRESETS)
            color = names[(names.index(color) + 1) % len(names)]
            settings.ranges = PRESETS[color]
            print("cloak colour:", color)
        elif key == ord("v"):
            settings.robust = not settings.robust
            print("mask:", "robust" if settings.robust else "basic")
        elif key == ord("f"):
            settings.fill_holes = not settings.fill_holes
            print("hole filling:", settings.fill_holes)
        elif key == ord("h"):
            show_hsv = not show_hsv
            if not show_hsv:
                cv2.destroyWindow("HSV channels")
        elif key == ord("s"):
            path = os.path.join(out_dir, f"shot_{time.strftime('%H%M%S')}.png")
            cv2.imwrite(path, image)
            print("saved", path)
        elif key == ord("r"):
            if writer is None:
                path = os.path.join(out_dir, f"cloak_{time.strftime('%H%M%S')}.mp4")
                h, w = image.shape[:2]
                fps = cap.get(cv2.CAP_PROP_FPS) or 30
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                print("recording", path)
            else:
                writer.release()
                writer = None
                print("recording stopped")

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()
