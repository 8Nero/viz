"""Explore a gallery session. See tests/data/README.md for setup and press / for all keys."""

import argparse

PRESETS = {
    "ibl": {"center": 19, "span": 14},
    "head_direction": {"center": 15, "span": 10},
    "dlc": {"center": 5, "span": 10},
    "lfp": {"center": 600.5, "span": 1},
}


def demo(recording="ibl"):
    import viz
    from tests.data import gallery

    session = getattr(gallery, recording)()
    if recording == "head_direction":
        manifold, direction = session["manifold"], "preferred_direction"
        session["manifold"] = viz.Path(
            manifold, *manifold.columns[:2], reference=manifold.time_support
        )
        session["units"] = viz.Raster(session["units"], sort_by=direction, color_by=direction)
    elif recording == "dlc":
        session["skeleton"] = viz.Traces(session["skeleton"], unit="px", scale="independent")
    elif recording == "lfp":
        session["lfp"] = viz.Traces(
            session["lfp"], unit="counts", sort_by="group", color_by="group"
        )
    return viz.show(session, guides="bars", **PRESETS[recording])


if __name__ == "__main__":
    import viz

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", default="ibl", choices=PRESETS)
    viewer = demo(parser.parse_args().recording)
    viz.run()
