import numpy as np

from invisibility_cloak import PRESETS, Cloak, CloakSettings, composite, feather
from invisibility_cloak.cli import build_parser


def test_composite_extremes():
    a = np.full((4, 4, 3), 10, np.uint8)
    b = np.full((4, 4, 3), 200, np.uint8)
    assert (composite(a, b, np.ones((4, 4, 1), np.float32)) == 200).all()
    assert (composite(a, b, np.zeros((4, 4, 1), np.float32)) == 10).all()


def test_feather_range():
    m = np.zeros((50, 50), np.uint8)
    m[10:40, 10:40] = 255
    alpha = feather(m, 3.0)
    assert alpha.shape == (50, 50, 1)
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0


def test_cloak_makes_the_cloak_disappear(background, cloak_frame):
    for robust in (True, False):
        cloak = Cloak(background, CloakSettings(ranges=PRESETS["blue"], robust=robust))
        out = cloak(cloak_frame).image
        diff = np.abs(out[160:350, 250:430].astype(int) - background[160:350, 250:430]).mean()
        assert diff < 2.0, (robust, diff)


def test_cloak_with_alignment_and_exposure(background, cloak_frame):
    settings = CloakSettings(ranges=PRESETS["blue"], align=True, match_exposure=True)
    out = Cloak(background, settings)(cloak_frame).image
    diff = np.abs(out[160:350, 250:430].astype(int) - background[160:350, 250:430]).mean()
    assert diff < 4.0


def test_cli_parses_both_commands():
    p = build_parser()
    assert p.parse_args(["live", "--color", "green"]).color == "green"
    args = p.parse_args(["video", "in.mp4", "--background-span", "1", "4", "--compare"])
    assert args.background_span == [1.0, 4.0] and args.compare
