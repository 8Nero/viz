"""Draw guides and marks in screen space from the visible data."""

import math
from functools import partial
from time import perf_counter

import numpy as np
from imgui_bundle import imgui

from .scales import ticks
from .theme import mix, u32, veil
from .widgets import FONT_SIZE, NAME, text_width, typeset

SLIM = 60  # pixels of a view whose name is in the middle of its height
PLATE = 0.95  # opacity behind a label. At 0.8 white video turned the plate mid grey
THIN = 0.7  # behind the name of a row, so that its ticks and lines are seen through it


def corner(view):
    """Where the name of a view starts. In a view too low for a corner it is centered."""
    left, top, _, height = view.subplot.viewport.rect
    if view.noun == "interval" and not view.headroom:
        height /= view.lanes  # it stands in the first row
    return left + 10, top + (height / 2 if height < SLIM else 17) - NAME / 2


def wrapped_text(draw, position, color, text, wrap):
    """Match the size that calc_text_size gives for the same wrap width."""
    font = imgui.get_font(), imgui.get_font_size()
    draw.add_text(*font, position, u32(color), text, wrap_width=wrap)


def centered(draw, rect, color, text):
    left, top, width, height = rect
    size = imgui.calc_text_size(text)
    draw.add_text((left + (width - size.x) / 2, top + (height - size.y) / 2), color, text)


def plate(draw, x, y, size, colors):
    """Keep small in-plot labels legible where they cross the data."""
    low, high = (x - 5, y - 3), (x + size.x + 5, y + size.y + 3)
    draw.add_rect_filled(low, high, u32(colors.surface, PLATE), 4)


def scale_bar(draw, start, end, colors):
    """The line of a scale bar. A thin casing hides less of the data than a plate."""
    (x0, y0), (x1, y1) = start, end
    draw.add_rect_filled((x0 - 2, y0 - 2), (x1 + 3, y1 + 3), u32(colors.surface, PLATE))
    draw.add_line(start, end, u32(colors.bright), 1.5)


def on_screen(subplot, points):
    """Where the points of a path lie on the canvas."""
    left, top, width, height = subplot.viewport.rect
    (x0, x1), (y0, y1) = subplot.x_range, subplot.y_range
    x, y = np.asarray(points, dtype=float).T
    return np.column_stack(
        (left + (x - x0) / (x1 - x0) * width, top + (y1 - y) / (y1 - y0) * height)
    )


def marker(draw, point, ink, edge):
    draw.add_circle_filled(point, 5, u32(edge))
    draw.add_circle_filled(point, 3.5, u32(ink))


def _tick_label(draw, colors, text, x, y, align=0, ink=None, opacity=1.0):
    """Small, backed labels inside the viewport. Never change the camera or docks."""
    text = typeset(text)
    size = imgui.calc_text_size(text)
    x, y = round(x - align * size.x), round(y - size.y / 2)
    draw.add_rect_filled(
        (x - 3, y - 1), (x + size.x + 3, y + size.y + 1), u32(colors.surface, opacity), 3
    )
    draw.add_text((x, y), u32(ink or colors.text), text)


def _row_label(draw, panel, row, y, ink=None):
    """The name of a display row. Over the colors of an image it needs a full plate."""
    left, name = panel.subplot.viewport.rect[0], panel.track.row_names[panel.order[row]]
    opacity = 1.0 if panel.heatmap else THIN
    _tick_label(draw, panel.colors, name, left + 10, y, ink=ink, opacity=opacity)


def _axis_marks(panel, unit=""):
    """Place on the canvas and label of round values on the scale of the rows or the trace."""
    (top, height), axis = panel.lane, panel.axis
    if axis is None:
        scale = panel.scale.row(panel.rows.loaded[0])
        marks = ticks(scale.center, scale.spacing, height, 40)
        return [(top + height - y, text + unit) for y, text in marks]
    unit = f" {axis.unit}" if axis.unit and axis.turn is None else ""
    marks = axis.ticks((1 - axis.margin) * height)
    return [(top + height * (1 - float(axis.fraction(q))), text + unit) for q, text in marks]


def _level(draw, panel, left, right, y):
    """A line across the plot. An edge sets it off from the colors of an image."""
    y, colors = math.floor(y), panel.colors
    ink = u32(mix(colors.surface, colors.bright, 0.08))
    if panel.heatmap:
        draw.add_rect_filled((left, y - 1), (right, y + 2), u32(colors.surface, 0.35))
        ink = u32(colors.bright, 0.35)
    draw.add_rect_filled((left, y), (right, y + 1), ink)


def value_axis(draw, panel):
    """Label the scale that the rows lie on, at the right edge of lines across the plot."""
    left, top, width, height = panel.subplot.viewport.rect
    colors = panel.colors
    ink = colors.text if panel.axis else colors.hint
    draw.push_clip_rect((left, top), (left + width, top + height))
    for y, label in _axis_marks(panel):  # the name line has the unit of a trace
        # Leave room for the corner tools.
        if not top + 34 <= y <= top + height - 8:
            continue
        end = left + width - text_width(label) - 18
        _level(draw, panel, left, end, y)
        _tick_label(draw, colors, label, left + width - 10, y, 1, ink)
    draw.pop_clip_rect()


def box(draw, panel):
    """Frame the existing plot and put inward ticks on its data axes. Time has the ruler."""
    left, top, width, height = panel.subplot.viewport.rect
    if width < 8 or height < 8:
        return
    right, bottom = left + width, top + height
    colors = panel.colors
    ink = u32(colors.muted)
    draw.push_clip_rect((left, top), (right, bottom))
    draw.add_rect((left, top), (right, bottom), ink)
    path = panel.state is not None
    suffix, last = panel.state.suffix if path else "", left + 4
    low, high = panel.subplot.x_range
    for dx, label in ticks((low + high) / 2, high - low, width, 76) if path else ():
        x = left + dx
        if not 3 <= dx <= width - 3:
            continue
        draw.add_line((x, bottom - 6), (x, bottom), ink)
        text = label + suffix
        half = imgui.calc_text_size(text).x / 2
        if height >= 48 and last < x - half and x + half < right - 4:
            _tick_label(draw, colors, text, x, bottom - 15, 0.5)
            last = x + half + 14

    unit = ""
    if path:
        low, high = panel.subplot.y_range
        marks = ticks((low + high) / 2, high - low, height, 40)
        marks, unit = [(bottom - dy, label) for dy, label in marks], suffix
    elif panel.axis is not None or panel.has_trace and len(panel.labels) == 1:
        marks = _axis_marks(panel, f" {panel.value_unit}")
    elif panel.areas:
        marks = [(bottom - dy, label) for dy, label in ticks(0.5, 1.0, height, 40)]
    elif (
        panel.primary.enabled
        and (panel.has_trace or panel.heatmap or panel.track.kind == "events")
        and panel.track.row_names != (panel.name,)  # the corner says that already
    ):
        # Row offsets identify channels. Amplitudes may have independent fits.
        marks = (
            (top + panel.row_center(i) * height, panel.track.row_names[panel.order[i]])
            for i in range(0, len(panel.labels), max(1, math.ceil(32 / panel.row_height)))
        )
    else:
        marks = ()
    for y, label in marks:
        if not top + 3 <= y <= bottom - 3:
            continue
        draw.add_line((left, y), (left + 6, y), ink)
        label += unit
        if top + 33 < y < bottom - (32 if path else 10) and (
            imgui.calc_text_size(label).x < width / 4
        ):
            _tick_label(draw, colors, label, left + 9, y)
    draw.pop_clip_rect()


def box_axes(draw, panel, edges, middle, ticked):
    """Name each axis of a box at its high end, and with `ticked` put a scale beside it.

    An edge is a name, the values at its ends and their places on the canvas. No text covers
    another one: a name then stands beside its edge, and a number is left out.
    """
    left, top, width, height = panel.subplot.viewport.rect
    corner, opposite = np.array([left + 1, top + 1]), np.array([left + width, top + height]) - 1
    colors, unit = panel.colors, panel.state.suffix.strip()
    taken = []

    def write(text, ink, *spots):
        """Each spot is a place, the direction from it to the text and the gap between."""
        size = imgui.calc_text_size(typeset(text))
        half = np.array([size.x, size.y]) / 2 + (3, 1)  # with its plate
        for place, away, gap in spots:
            center = place + away * (gap + abs(away) @ half)
            center = np.clip(center, corner + half, opposite - half)
            if not any((abs(center - other) < half + room).all() for other, room in taken):
                taken.append((center, half))
                _tick_label(draw, colors, text, *center.tolist(), 0.5, ink)
                return

    draw.push_clip_rect((left, top), (left + width, top + height))
    scales = []
    for name, (low, high), (start, stop) in edges:
        length = math.dist(start, stop)
        if length < 24:
            continue  # it points at the viewer
        along = (stop - start) / length
        out = np.array([along[1], -along[0]])
        out *= math.copysign(1, out @ ((start + stop) / 2 - middle))
        if ticked and unit:
            name = f"{name} ({unit})"
        # Beside the edge a name leaves room for the numbers, or else takes their place.
        gaps = (10 + abs(out) @ (30, 13), 6) if ticked else (6,)
        beside = [
            (start + k * (stop - start), out, gap) for gap in gaps for k in (0.5, 0.8, 0.2)
        ]
        write(name, colors.bright if ticked else colors.text, (stop, along, 8), *beside)
        apart = 40 + 30 * abs(along[0])  # words need more room side by side
        for at, label in ticks((low + high) / 2, high - low, length, apart) if ticked else ():
            scales.append((label, start + along * at, out))
    for label, place, out in scales:
        draw.add_line(tuple(place), tuple(place + 5 * out), u32(colors.muted))
        write(label, colors.text, (place, out, 7))
    draw.pop_clip_rect()


def stem(draw, panel, point, foot):
    """From a pointed sample down to the floor of its box."""
    left, top, width, height = panel.subplot.viewport.rect
    draw.push_clip_rect((left, top), (left + width, top + height))
    draw.add_line(tuple(point), tuple(foot), u32(panel.colors.bright, 0.5))
    draw.pop_clip_rect()


def amplitude_bar(draw, panel, row=None):
    """Keep the shared bar in the corner. Pointing at a channel brings it there."""
    left, top, width, height = panel.subplot.viewport.rect
    if row is None and len(panel.labels) > 1 and panel.scale.independent:
        return  # There is no common amplitude across independently fitted channels.
    scale = panel.scale.row(panel.rows.loaded[0 if row is None else row])
    row_height = panel.row_height
    limit = min(80, 0.3 * height, max(24, 0.75 * row_height))
    if row is None:
        limit = min(limit, height - 31)
    if limit < 12 or not scale.known:
        return
    distance, length = scale.bar(row_height, limit)
    text = f"{distance:g} {panel.value_unit}"
    size = imgui.calc_text_size(text)
    if size.x + 42 > width:
        return
    x = math.floor(left + width - max(46, size.x + 26))
    y = top + height - 19
    if row is not None:
        mid = top + panel.row_center(row) * height
        y = min(top + height - 10, max(top + length + 10, mid + length / 2))
        # Move sideways to clear the corner tools. The height stays tied to the channel.
        if y - length < top + 30:
            x -= 100
        x = max(left + 10, x)
    scale_bar(draw, (x, y - length), (x, y), panel.colors)
    x, y = x + 8, y - (length + size.y) / 2
    plate(draw, x, y, size, panel.colors)
    draw.add_text((x, y), u32(panel.colors.bright), text)


def selected_row(draw, panel):
    """Name the selected row at the left edge and mark its height."""
    left, top, width, height = panel.subplot.viewport.rect
    colors, row = panel.colors, panel.picked_row
    y, dy = top + panel.row_center(row) * height, panel.row_height
    draw.push_clip_rect((left, top), (left + width, top + height))
    if panel.heatmap and dy > 5:
        low, high = (left, y - dy / 2), (left + width, y + dy / 2)
        draw.add_rect(low, high, u32(colors.surface), thickness=3)
        draw.add_rect(low, high, u32(colors.bright))
    else:  # a line all along a low row would hide it
        half = max(1.5, dy / 2 - 1)
        low, high = (left, y - half - 1), (left + 4, y + half + 1)
        draw.add_rect_filled(low, high, u32(colors.surface))
        draw.add_rect_filled((left, y - half), (left + 3, y + half), u32(colors.bright))
    if (y := _picked_label(panel)) is not None:
        _row_label(draw, panel, row, y)
    draw.pop_clip_rect()


def _picked_label(panel):
    """The middle of the label of the selected row, or None if only the name line can tell it."""
    _, top, _, height = panel.subplot.viewport.rect
    y = panel.row_center(panel.picked_row) * height
    free = min(max(y, 33), height - 9)  # clear of the name line and of the lower edge
    beside = abs(free - y) <= max(8, panel.row_height / 2)
    return top + free if height >= SLIM and beside else None


def row_names(draw, panel, pointed):
    """Name the rows at the left edge, as many as have room, and the pointed one before others.

    On a scale, which has an axis instead, only the pointed one has a name.
    """
    left, top, width, height = panel.subplot.viewport.rect
    count, colors = len(panel.labels), panel.colors
    every = max(1, math.ceil(FONT_SIZE / panel.row_height))
    rows = range(0, count, every) if panel.axis is None else ()
    # The selected row has a label of its own.
    own = None if panel.picked_row is None else _picked_label(panel)
    taken = [] if own is None else [own]
    draw.push_clip_rect((left, top), (left + width, top + height))
    for row in (*(() if pointed is None else (pointed,)), *rows):
        y = top + panel.row_center(row) * height
        # The name line covers the rows below it.
        if y < top + 32 or height < SLIM or any(abs(y - other) < FONT_SIZE for other in taken):
            continue
        # Over ticks that show through, the hint color would be too faint.
        quiet = colors.hint if panel.heatmap else colors.text
        ink = colors.bright if row == pointed else quiet
        _row_label(draw, panel, row, y, ink)
        if row == pointed:
            taken.append(y)
    draw.pop_clip_rect()


def sample_dots(draw, panel, window, t, row, ink, edge):
    """Mark the loaded sample next to t on each line of a row."""
    left, top, width, height = panel.subplot.viewport.rect
    dy, first = panel.row_height, panel.lane[0]
    draw.push_clip_rect((left, top), (left + width, top + height))
    for layer, (time, value) in panel.samples_at(t, row).items():
        if panel.has_trace:
            scale, middle = panel.scale.row(panel.rows.loaded[row]), first + (row + 0.5) * dy
        else:  # a line over an image
            scale, middle = layer.scale, first + dy / 2
        point = panel.x(time, window), scale.screen_y(value, middle, dy)
        marker(draw, point, ink, edge)
    draw.pop_clip_rect()


def late_line(draw, view):
    """A short line that runs along the top of a view as long as its data is late."""
    left, top, width, _ = view.subplot.viewport.rect
    start = left + width * (perf_counter() / 1.6 % 1 * 1.24 - 0.24)
    low, high = max(left, start), min(left + width, start + 0.24 * width)
    draw.add_rect_filled((low, top), (high, top + 2), u32(view.colors.text))


def draw_rule(draw, top, bottom, x, color, width=1):
    """A filled pixel column, which stays crisp at any display scale."""
    draw.add_rect_filled((x, top), (x + width, bottom), color)


def timeline(panels, window, epoch, span, pointer, hovered, axes):
    """Align what belongs to a time across the visible time plots: the cursor, the pointer, the
    selected `epoch` and the measured `span`.

    A cursor out of view leaves no mark.
    """
    draw = imgui.get_background_draw_list()
    colors = panels[0].colors
    for panel in panels:
        left, top, width, height = panel.subplot.viewport.rect
        if width <= 0 or height <= 4:
            continue
        rule = partial(draw_rule, draw, top, top + height)
        # The selected interval has an outline in its own plot.
        edges = [] if epoch is None or panel.track.kind == "intervals" else epoch
        marks = [(t, u32(colors.bright, 0.35)) for t in edges]
        marks += [(t, u32(colors.bright, 0.6)) for t in span or ()]
        if span is not None:
            low, high = (min(max(panel.x(t, window), left), left + width) for t in span)
            draw.add_rect_filled((low, top), (high, top + height), veil(colors, 0.09))
        if pointer is not None:
            marks.append((pointer, u32(colors.bright, 0.5 if panel is hovered else 0.28)))
        for t, ink in marks:
            x = math.floor(panel.x(t, window))
            if left <= x <= left + width:
                rule(x, ink)
        if window.in_view:
            x = min(math.floor(panel.x(window.time, window)), math.ceil(left + width) - 2)
            if panel.primary.fills:
                # Set the cursor off from pale cells. On lines, events and bands this edge
                # would hide a spike or a short epoch.
                bottom = top + height - max(2, panel.strips)
                draw_rule(draw, top, bottom, x - 1, u32(colors.surface), width=4)
            rule(x, u32(colors.bright), 2)
            if panel.track.kind == "events":
                panel.primary.over_cursor(draw, window.time, x)
        if panel.track.kind == "events":
            panel.primary.draw_picked(draw, window)  # also where the cursor is
        if axes:
            box(draw, panel)
