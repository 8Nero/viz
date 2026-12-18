"""Colors for the graphics and the ImGui overlays, in one place.

Neutral surfaces and a single accent follow Rerun's dark theme. The accent marks state,
such as playing or looping. Data keeps its own colors.
"""

SURFACE = "#0d0d0d"  # plots and the control bar
RAISED = "#171717"  # label gutter, fields and popups
DIVIDER = "#353434"
TEXT = "#cccccc"
MUTED = "#8f8f8f"  # row labels, status messages and descriptions
ACCENT = "#186add"
WARNING = "#ffbb73"  # a view that trails the cursor
ERROR = "#ff9393"

TRACE = "#72dace"
EVENT = "#ffbb73"
INTERVAL = "#243d60"
INTERVAL_ACTIVE = "#355796"  # the interval under the cursor
INTERVAL_LABEL = "#c8e9fe"
INTERVAL_TINT = "#92c2ff"  # drawn faintly over the other time plots


def u32(color, alpha=1.0):
    """Pack "#rrggbb" as the 0xAABBGGRR integer that ImGui draw lists take."""
    red, green, blue = bytes.fromhex(color[1:])
    return round(255 * alpha) << 24 | blue << 16 | green << 8 | red
