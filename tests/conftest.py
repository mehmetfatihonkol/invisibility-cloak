import cv2
import numpy as np
import pytest

BLUE = (200, 90, 20)  # BGR, a saturated blue like a matte paper (H ~ 108)
NAVY = (60, 35, 25)  # dark navy jacket: blue-ish hue but dark
SKIN = (130, 160, 210)  # BGR skin tone
WARM_BG = (40, 120, 200)  # orange-ish room


@pytest.fixture
def background() -> np.ndarray:
    """A textured, warm 'room' (texture gives SIFT something to match)."""
    rng = np.random.default_rng(0)
    img = np.full((480, 640, 3), WARM_BG, np.uint8)
    noise = rng.integers(0, 60, (60, 80, 3), dtype=np.uint8)
    img = cv2.add(img, cv2.resize(noise, (640, 480), interpolation=cv2.INTER_NEAREST))
    for _ in range(40):
        x, y = rng.integers(0, 620), rng.integers(0, 460)
        cv2.circle(
            img, (int(x), int(y)), int(rng.integers(4, 18)), rng.integers(0, 255, 3).tolist(), -1
        )
    return img


@pytest.fixture
def cloak_frame(background: np.ndarray) -> np.ndarray:
    """Background + blue cloak with a pale glare stripe + navy jacket + a finger."""
    f = background.copy()
    cv2.rectangle(f, (140, 380), (500, 479), NAVY, -1)  # jacket below the cloak
    cv2.rectangle(f, (200, 150), (440, 360), BLUE, -1)  # the cloak
    cv2.line(f, (320, 150), (320, 360), (240, 215, 220), 10)  # glare: pale lilac stripe
    cv2.rectangle(f, (190, 230), (230, 250), SKIN, -1)  # a finger over the cloak edge
    return f
