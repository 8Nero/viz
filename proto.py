"""Explore a gallery session. See tests/data/README.md for setup and press ? for controls."""

import argparse

PRESETS = {
    "ibl": {"center": 19, "span": 14},
    "head_direction": {"center": 15, "span": 10},
    "dlc": {"center": 5, "span": 10, "units": {"skeleton": "px"}},
    "lfp": {"center": 600.5, "span": 1, "units": {"lfp": "counts"}},
}


def demo(recording="ibl"):
    import viz
    from tests.data import gallery

    if recording not in PRESETS:
        raise ValueError(f"Unknown recording {recording!r}")
    session = getattr(gallery, recording)()
    viewer = viz.show(session, guides="bars", **PRESETS[recording])
    if recording == "ibl":
        viewer.show("trials")
    elif recording == "head_direction":
        manifold = session["manifold"]
        viewer.set_state_space(
            "manifold", *manifold.columns[:2], reference=manifold.time_support
        )
        viewer.sort_by("units", "order")
        viewer.color_by("units", "peak", palette="phase")
    elif recording == "dlc":
        viewer.set_scale("skeleton", "independent")
    elif recording == "lfp":
        viewer.sort_by("lfp", "group")
        viewer.color_by("lfp", "group")
    return viewer


if __name__ == "__main__":
    import viz

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", default="ibl", choices=PRESETS)
    viewer = demo(parser.parse_args().recording)
    viz.run()
