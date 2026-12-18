"""Explore one local gallery session at a time.

    uv run --locked proto04.py ibl
    uv run --locked proto04.py head_direction
    uv run --locked proto04.py dlc
    uv run --locked proto04.py lfp

Drag a track to pan, scroll to zoom and hold Shift to inspect a frame or trial.
Space plays or pauses. S toggles scales, T changes theme and R resets the view.
Press ? to list every key.
"""

import argparse


def demo(recording="ibl"):
    import viz
    from tests.data import gallery

    if recording == "ibl":
        # 12–26 s covers four trials and 177 licks across three camera views.
        return viz.show(gallery.ibl(), center=19, span=14, scales=True)
    if recording == "head_direction":
        return viz.show(gallery.head_direction(), center=15, span=10, scales=True)
    if recording == "dlc":
        return viz.show(gallery.dlc(), center=5, span=10, scales=True, units={"skeleton": "px"})
    if recording == "lfp":
        return viz.show(
            gallery.lfp(), center=600.5, span=1, scales=True, units={"lfp": "counts"}
        )
    raise ValueError(f"Unknown recording {recording!r}")


if __name__ == "__main__":
    import viz

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "recording", nargs="?", default="ibl", choices=["ibl", "head_direction", "dlc", "lfp"]
    )
    viewer = demo(parser.parse_args().recording)
    viz.run()
