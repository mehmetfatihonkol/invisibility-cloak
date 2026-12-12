import numpy as np

from invisibility_cloak.mask import PRESETS, basic_mask, fill_holes, robust_mask


def coverage(mask: np.ndarray, y0: int, y1: int, x0: int, x1: int) -> float:
    return float((mask[y0:y1, x0:x1] > 0).mean())


def test_basic_mask_finds_cloak_and_fills_glare(cloak_frame):
    m = basic_mask(cloak_frame, PRESETS["blue"])
    assert coverage(m, 160, 350, 250, 430) == 1.0  # includes the glare stripe
    assert coverage(m, 0, 100, 0, 640) == 0.0  # the room stays visible


def test_robust_mask_keeps_glare_jacket_and_finger(cloak_frame):
    m = robust_mask(cloak_frame, PRESETS["blue"])
    assert coverage(m, 160, 350, 250, 430) == 1.0  # glare filled
    assert coverage(m, 400, 479, 150, 490) == 0.0  # navy jacket not erased
    assert coverage(m, 234, 246, 192, 222) == 0.0  # finger protected
    assert coverage(m, 0, 100, 0, 640) == 0.0


def test_robust_mask_ignores_small_specks(background):
    f = background.copy()
    f[100:110, 100:110] = (200, 90, 20)  # 100 px of blue: noise, not a cloak
    assert robust_mask(f, PRESETS["blue"]).sum() == 0


def test_robust_mask_scales_with_resolution(cloak_frame):
    import cv2

    small = cv2.resize(cloak_frame, (320, 240), interpolation=cv2.INTER_AREA)
    m = robust_mask(small, PRESETS["blue"])
    assert coverage(m, 80, 175, 125, 215) == 1.0


def test_fill_holes_closes_holes_touching_the_edge():
    m = np.zeros((100, 100), np.uint8)
    m[20:80, 0:60] = 255
    m[40:60, 0:20] = 0  # a hole open to the left edge
    assert fill_holes(m, min_area=100)[40:60, 0:20].all()


def test_red_preset_wraps_around_hue_zero():
    import cv2

    f = np.zeros((200, 200, 3), np.uint8)
    f[:, :100] = (20, 20, 220)  # red, hue ~ 0
    f[:, 100:] = (60, 20, 220)  # crimson, hue ~ 175
    hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
    assert hsv[0, 0, 0] < 10 and hsv[0, 150, 0] > 170
    assert basic_mask(f, PRESETS["red"]).all()
