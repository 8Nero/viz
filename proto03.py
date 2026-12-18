"""Linked Pynapple trace and raster prototype.

    uv run proto03.py head_direction
    uv run proto03.py lfp

Drag to pan, scroll to zoom, double-click to center, or hold Shift to read time.
Scrub the bottom bar or Ctrl-click the time and window fields for exact values.
Space toggles playback, Left/Right step by a quarter window, Up/Down zoom,
and R restores the opening window.
"""

import argparse

from viz import run, show


def demo(recording):
    from tests.data.gallery import head_direction, lfp

    if recording == "head_direction":
        session = head_direction(include_video=False)
        return show(
            {"Units": session["units"], "Isomap": session["manifold"]},
            center=15, span=10,
        )
    return show({"LFP": lfp()["lfp"]}, center=600.5, span=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "recording", choices=["head_direction", "lfp"], nargs="?", default="head_direction"
    )
    args = parser.parse_args()
    viewer = demo(args.recording)
    run()
