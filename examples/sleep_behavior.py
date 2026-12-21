"""Ten minutes of synthetic sleep stages and behavior on one clock."""

import numpy as np
import pynapple as nap

import viz


def _intervals(rows, *fields):
    """Convert adjacent annotations to disjoint closed intervals, keeping real gaps."""
    starts, stops, *columns = zip(*rows)
    ends = np.array(stops, dtype=float)
    # Match Pynapple's one-microsecond adjustment at a shared boundary.
    ends[:-1] -= 1e-6 * (ends[:-1] == starts[1:])
    metadata = {key: list(values) for key, values in zip(fields, columns, strict=True)}
    return nap.IntervalSet(starts, ends, metadata=metadata)


def session():
    stages = [
        (0, 72, "Wake"),
        (72, 153, "NREM"),
        (153, 183, "REM"),
        (183, 209, "Wake"),
        (209, 260, "NREM"),
        (260, 265, "Wake"),
        (265, 276, "NREM"),
        (276, 318, "REM"),
        (318, 360, "NREM"),
        (360, 425, "Wake"),
        (425, 504, "NREM"),
        (504, 538, "REM"),
        (538, 600, "Wake"),
    ]

    # Behavior is scored separately. Rest can span a change in sleep stage.
    # The unscored behavior gap from 195 to 207 s falls during Wake.
    bouts = [
        (0, 22, "Explore", "Arena"),
        (22, 37, "Groom", "Nest"),
        (37, 52, "Feed", "Feeder"),
        (52, 66, "Explore", "Arena"),
        (66, 184, "Rest", "Nest"),
        (184, 195, "Groom", "Nest"),
        (207, 261, "Rest", "Nest"),
        (261, 264, "Groom", "Nest"),
        (264, 362, "Rest", "Nest"),
        (362, 379, "Explore", "Arena"),
        (379, 401, "Feed", "Feeder"),
        (401, 409, "Groom", "Feeder"),
        (409, 421, "Explore", "Arena"),
        (421, 539, "Rest", "Nest"),
        (539, 551, "Groom", "Nest"),
        (551, 567, "Explore", "Arena"),
        (567, 586, "Feed", "Feeder"),
        (586, 600, "Explore", "Arena"),
    ]
    return {
        "Sleep": _intervals(stages, "stage"),
        "Behavior": _intervals(bouts, "action", "location"),
    }


def demo():
    viewer = viz.show(session(), center=300, span=600, scales=True)
    viewer.group_intervals("Sleep", "stage", separate=True)
    viewer.group_intervals("Behavior", "action", separate=True)
    viewer.color_intervals("Behavior", palette="tab10")
    return viewer


if __name__ == "__main__":
    viewer = demo()
    viz.run()
