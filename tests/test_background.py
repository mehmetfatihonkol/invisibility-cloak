import cv2
import numpy as np

from invisibility_cloak.background import (
    BackgroundAligner,
    border_mask,
    match_exposure,
    median_background,
)


def test_median_removes_a_passing_object(background):
    frames = [background.copy() for _ in range(5)]
    frames[2][100:200, 100:200] = 0  # someone walks through in one frame
    assert np.array_equal(median_background(frames), background)


def test_aligner_recovers_a_small_camera_shift(background):
    shift = np.float32([[1, 0, 6], [0, 1, -4]])
    frame = cv2.warpAffine(background, shift, (640, 480), borderMode=cv2.BORDER_REPLICATE)
    aligner = BackgroundAligner(background, smoothing=0.0)
    t = aligner.estimate(frame)
    assert abs(t[0, 2] - 6) < 1.0 and abs(t[1, 2] + 4) < 1.0


def test_aligner_rejects_implausible_transforms(background):
    aligner = BackgroundAligner(background)
    assert not aligner.plausible(np.float32([[2, 0, 0], [0, 2, 0]]), (480, 640))
    assert not aligner.plausible(np.float32([[1, 0, 300], [0, 1, 0]]), (480, 640))
    assert aligner.plausible(np.float32([[1, 0, 3], [0, 1, 2]]), (480, 640))


def test_match_exposure_follows_a_brighter_frame(background):
    brighter = cv2.convertScaleAbs(background, alpha=1.2, beta=0)
    region = border_mask(background.shape)
    matched = match_exposure(background, brighter, region)
    err_before = np.abs(background.astype(int) - brighter).mean()
    err_after = np.abs(matched.astype(int) - brighter).mean()
    assert err_after < 0.25 * err_before
