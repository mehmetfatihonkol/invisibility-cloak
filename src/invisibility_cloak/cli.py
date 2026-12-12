"""Command line entry point: ``invisibility-cloak live|video``."""

from __future__ import annotations

import argparse
from typing import List, Optional

from .mask import PRESETS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="invisibility-cloak",
        description="Harry Potter's invisibility cloak with Python, OpenCV and NumPy.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    live = sub.add_parser("live", help="real-time cloak on your webcam")
    live.add_argument("--color", choices=list(PRESETS), default="blue")
    live.add_argument(
        "--camera", type=int, default=0, help="camera index (try 1 for an external one)"
    )
    live.add_argument("--width", type=int, default=1280)
    live.add_argument("--height", type=int, default=720)
    live.add_argument(
        "--lock", action="store_true", help="lock exposure + white balance after warm-up"
    )
    live.add_argument("--basic", action="store_true", help="use the classic single-threshold mask")
    live.add_argument("--align", action="store_true", help="re-align the background every frame")

    video = sub.add_parser("video", help="apply the cloak to a recorded video")
    video.add_argument("input", help="video with you holding the cloak")
    video.add_argument("-o", "--output", default="cloak.mp4")
    video.add_argument(
        "--background",
        help="image of the empty scene, or a video (default: the input itself)",
    )
    video.add_argument(
        "--background-span",
        nargs=2,
        type=float,
        default=(0.0, 3.0),
        metavar=("START", "END"),
        help="seconds of the empty scene in the background video (default: 0 3)",
    )
    video.add_argument("--start", type=float, default=0.0, help="first second to process")
    video.add_argument("--end", type=float, help="last second to process")
    video.add_argument("--color", choices=list(PRESETS), default="blue")
    video.add_argument("--width", type=int, default=1080, help="output width (0 = original)")
    video.add_argument("--compare", action="store_true", help="original and result side by side")
    video.add_argument("--no-align", action="store_true", help="the camera did not move at all")
    video.add_argument("--no-exposure", action="store_true", help="skip exposure matching")
    return p


def main(argv: Optional[List[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "live":
        from .live import run

        run(
            color=args.color,
            camera=args.camera,
            width=args.width,
            height=args.height,
            lock=args.lock,
            robust=not args.basic,
            align=args.align,
        )
    else:
        from .video import process

        process(
            args.input,
            args.output,
            background=args.background or args.input,
            background_span=tuple(args.background_span),
            start=args.start,
            end=args.end,
            color=args.color,
            width=args.width or None,
            compare=args.compare,
            align=not args.no_align,
            match_exposure=not args.no_exposure,
        )


if __name__ == "__main__":
    main()
