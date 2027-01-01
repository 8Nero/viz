"""What all views share: a named subplot, its colors and marks, and what is picked in it."""

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

from imgui_bundle import imgui

from ..style import overlays
from ..style.coloring import AUTOMATIC

GRACE = 0.4  # seconds a view may trail the cursor before it is marked, as in Rerun


@dataclass(frozen=True)
class Marks:
    """Factors on the automatic sizes, which still follow the plot, and the shape of traces."""

    shapes = "line", "steps", "dots"

    height: float = 1.0  # of event ticks
    width: float = 1.0
    opacity: float = 1.0
    shape: str = "line"  # "steps" hold each value, "dots" leave out the line
    brightness: float = 1.0  # of a video
    contrast: float = 1.0

    def __post_init__(self):
        if self.shape not in self.shapes:
            raise ValueError(f"shape must be one of {', '.join(self.shapes)}")
        for name in ("height", "width", "opacity", "brightness", "contrast"):
            object.__setattr__(self, name, float(getattr(self, name)))
        for name in ("height", "width", "brightness", "contrast"):
            if not 0 < getattr(self, name) < math.inf:
                raise ValueError(f"{name} must be a positive number")
        if not 0 < self.opacity <= 1:
            raise ValueError("opacity must be above 0 and at most 1")


class Hover(NamedTuple):
    """What lies under the pointer in one draw, and where a click there goes."""

    time: float | None  # None over a picture, except at a sample of a path
    row: int | None  # as displayed
    cell: tuple | None = None  # indices of an image or areas, or the place on a path
    item: int | None = None  # source position of the row, event, interval or body part
    snap: float | None = None  # exact time of a spike, an event, an end or a sample


def configure(subplot):
    subplot.toolbar = False
    # fastplotlib's own hover box reports vertices relative to the window, not session time.
    subplot.tooltip.enabled = False
    # Zero-width docks can still receive the pointer at an edge or on a dragged divider.
    for dock in subplot.docks.values():
        dock.tooltip.enabled = dock.controller.enabled = False
    subplot.title = ""
    subplot.title.font_size = 1
    subplot.frame.resize_handle.visible = False
    # The viewer owns the layout. Don't highlight or move the frame on pointer input.
    subplot.frame.plane.material.pick_write = False
    # The plot fills its frame, also the pixel of the empty title.
    subplot.frame.spacing.update(
        x0=0, sides=0, title_flanks=-1, resize_handle_space=0, bottom=-1
    )
    subplot.frame.reset_viewport()


class View:
    """A named subplot. The viewer places the visible ones and skips the rest."""

    areas = heatmap = None
    fits = False  # whether a range, colors or a camera can follow the data
    track = None  # the data of a plot over time
    filters = None  # what the values of the fields leave, if they can choose the rows
    bands = False  # whether the rows are intervals
    line_end = 0  # where the plate of the name line ended in the last draw
    has_guides = False  # whether there are values or rows to name beside the data
    guides = False  # whether these stay on screen when nothing points at the view
    late = False  # whether it has trailed the cursor for a while without an error
    columns = None  # source positions of the rows on show, if some can be hidden
    fields = color_fields = MappingProxyType({})  # what is known about each row, by name

    def __init__(self, subplot, name, type_name, colors):
        configure(subplot)
        self.subplot = subplot
        self.name = str(name)
        self.type_name = type_name  # the source type stays fixed across view changes
        self.visible = True
        self.marks = Marks()
        self.rules = {}  # what the user chose for the colors of each look
        self.preview = None  # a look and its rule while a list only points at one
        self.picked = None  # source position of the selected row, interval, event or body part
        self.pointed = None  # source position of the row that the inspector points at
        self.pointed_label = None  # or the code of a label of intervals
        self.chosen_fields = None  # the ones to show, None leaves them to viz
        self.set_theme(colors)

    @property
    def view_type(self):
        return self.type_name

    def look_issue(self, look):
        """Why the layout cannot choose this look, or None if the view supports it."""
        return f"{self.name} has only one look. Leave out {look!r}"

    def keeps(self, i):
        """Whether a row was left in by hand and by the filters, for the table."""
        return self.shows(i)

    @property
    def kept_count(self):
        return self.shown_count

    @property
    def told(self):
        """What is picked, or None as long as it is left out of the plot."""
        return self.picked if self.picked is not None and self.shows(self.picked) else None

    @property
    def shown_fields(self):
        """Names of the few fields that the inspector lists."""
        if self.chosen_fields is None:
            return self._usual_fields()
        # What is known at the moment depends on the look.
        known = self.fields.keys() | set(self.live_fields)
        return [name for name in self.chosen_fields if name in known]

    @property
    def chosen(self):
        """The color choice of the present look, whatever a list previews."""
        return self.rules.get(self.look, AUTOMATIC)

    def rule(self, look):
        """The color choice for "rows", "image", "path" or the "points" of a video."""
        if self.preview is not None and self.preview[0] == look:
            return self.preview[1]
        return self.rules.get(look, AUTOMATIC)

    def set_theme(self, colors):
        self.colors = colors
        self.subplot.frame.plane.material.color = colors.surface
        self.subplot.background_color = (colors.surface,)

    def resize(self):
        """Follow the marks, if the view has any."""

    def set_visible(self, visible):
        self.visible = visible
        self.subplot.scene.visible = self.subplot.frame.plane.visible = visible

    def place_at(self, rect, foot):
        """Take these pixels of the canvas and leave a foot of plain surface below them."""
        x, y, width, height = rect
        frame, outer = self.subplot.frame, (x, y, width, height + foot)
        bottom = foot - 1  # so -1 without a foot, as in `configure`
        if frame.spacing["bottom"] != bottom or tuple(frame.rect) != outer:
            frame.spacing["bottom"] = bottom
            frame.rect = outer

    def show_problem(self, draw, text, waiting):
        """Say why a read failed, below the name and legend or beside the name in a slim row."""
        left, top, width, height = self.subplot.viewport.rect
        slim = height < 56  # too low for two lines below the name
        corner = overlays.corner(self)
        side = self.line_end - left + 14 if slim else corner[0] - left
        wrap = max(40, width - 2 * side)
        size = imgui.calc_text_size(text, wrap_width=wrap)
        x = max(corner[0], left + (width - size.x) / 2)
        y = max(corner[1] if slim else top + 28, top + (height - size.y) / 2)
        if waiting > GRACE:
            text += "\nTrying again…"  # below, so that the message stays where it is
            size = imgui.calc_text_size(text, wrap_width=wrap)
        draw.push_clip_rect((left, top), (left + width, top + height))
        overlays.plate(draw, x, y, size, self.colors)
        overlays.wrapped_text(draw, (x, y), self.colors.error, text, wrap)
        draw.pop_clip_rect()
