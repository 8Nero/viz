"""Draw guides and marks in screen space from the visible data."""

import math
from functools import partial
from time import perf_counter

import numpy as np
from imgui_bundle import imgui

from .scales import multiples, tick_label, ticks
from .theme import u32, veil
from .widgets import FONT_SIZE, NAME, text_width, typeset

SLIM = 60  # pixels of a view whose name is in the middle of its height
OUT = 3  # height of the mark where a line leaves the plot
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


def scale_bar(draw, start, end, colors, ink=None):
    """The line of a scale bar. A thin casing hides less of the data than a plate."""
    (x0, y0), (x1, y1) = start, end
    draw.add_rect_filled((x0 - 2, y0 - 2), (x1 + 3, y1 + 3), u32(colors.surface, PLATE))
    draw.add_line(start, end, u32(ink or colors.bright), 1.5)


def on_screen(path, points):
    """Where points of a path lie on the canvas."""
    left, top, width, height = path.subplot.viewport.rect
    (x0, x1), (y0, y1) = path.ranges
    x, y = np.asarray(points, dtype=float).T
    return np.column_stack(
        (left + (x - x0) / (x1 - x0) * width, top + (y1 - y) / (y1 - y0) * height)
    )


def marker(draw, point, ink, edge):
    draw.add_circle_filled(point, 5, u32(edge))
    draw.add_circle_filled(point, 3.5, u32(ink))


def _tick_label(draw, colors, text, x, y, align=0, ink=None, opacity=1.0):
    """A small label on a plate. `align` is the share of its width to the left of x."""
    text = typeset(text)
    size = imgui.calc_text_size(text)
    x, y = round(x - align * size.x), round(y - size.y / 2)
    draw.add_rect_filled(
        (x - 3, y - 1), (x + size.x + 3, y + size.y + 1), u32(colors.surface, opacity), 3
    )
    draw.add_text((x, y), u32(ink or colors.text), text)


def _row_label(draw, panel, row, y, ink=None):
    """The name of a display row. A selected one, or one over an image, needs a full plate."""
    left, name = panel.subplot.viewport.rect[0], panel.track.row_names[panel.order[row]]
    opacity = 1.0 if panel.heatmap or row == panel.picked_row else THIN
    _tick_label(draw, panel.colors, name, left + 10, y, ink=ink, opacity=opacity)


def _value_marks(panel):
    """Round values of rows on a scale, areas or a trace, and their unit.

    Each is a place on the canvas and a label. The highest place comes first.
    """
    (top, height), axis = panel.lane, panel.axis
    if axis is not None:
        unit = axis.unit if axis.turn is None else ""
        marks = axis.ticks((1 - axis.margin) * height)
        places = [(top + height * (1 - float(axis.fraction(q))), text) for q, text in marks]
        return sorted(places), unit
    if panel.areas:  # their shares fill the plot from 0 to 1
        center, span = 0.5, 1.0
    else:
        scale = panel.scale.row(panel.rows.loaded[0])
        center, span = scale.center, scale.spacing
    places = [(top + height - y, text) for y, text in ticks(center, span, height, 40)]
    return sorted(places), panel.value_unit


def _level(draw, colors, left, right, y):
    """A line over an image or areas. An edge sets it off from their colors."""
    draw.add_rect_filled((left, y - 1), (right, y + 2), u32(colors.surface, 0.35))
    draw.add_rect_filled((left, y), (right, y + 1), u32(colors.bright, 0.35))


def _scale_ink(panel):
    """The color of a scale of traces: bright unless it is the range of the whole session."""
    own = panel.scale.locked or panel.scale.gain != 1
    return panel.colors.bright if own else panel.colors.text


def value_axis(draw, panel):
    """Label the values of a plot, at the right edge of lines across it, the top one with the unit.

    Return the end and the height of each line in pixels of the plot. Lines and ticks have them
    behind, where only the plot itself can draw them. Whatever fills the plot has them on top.
    """
    levels = []
    left, top, width, height = panel.subplot.viewport.rect
    draw.push_clip_rect((left, top), (left + width, top + height))
    marks, unit = _value_marks(panel)
    ink = None if panel.axis is not None or panel.areas else _scale_ink(panel)
    for y, label in marks:
        label = f"{label} {unit}".rstrip()
        room = text_width(label) + 18
        # Leave room for the corner tools, and most of a narrow plot for its data.
        if not top + 34 <= y <= top + height - 8 or room > width / 2:
            continue
        level = math.floor(y)
        if panel.primary.fills:
            _level(draw, panel.colors, left, left + width - room, level)
        else:
            levels.append((width - room, level - top))
        _tick_label(draw, panel.colors, label, left + width - 10, y, 1, ink)
        unit = ""
    draw.pop_clip_rect()
    return levels


def threshold_line(draw, panel, y):
    """A dashed line across a plot. An edge keeps it apart."""
    left, _, width, _ = panel.subplot.viewport.rect
    y, right, colors = round(y), left + width, panel.colors
    draw.add_rect_filled((left, y - 1), (right, y + 2), u32(colors.surface, 0.6))
    ink, x = u32(colors.bright, 0.8), left
    while x < right:
        draw.add_rect_filled((x, y), (min(x + 6, right), y + 1), ink)
        x += 10


def path_axes(draw, panel):
    """Put inward ticks with their values at the lower and the left edge of a flat path.

    The last value of each axis has the unit.
    """
    left, top, width, height = panel.subplot.viewport.rect
    if width < 8 or height < 8:
        return
    right, bottom = left + width, top + height
    colors, unit = panel.colors, panel.state.suffix
    (x0, x1), (y0, y1) = panel.state.ranges
    ink, free = u32(colors.muted), right - 4
    draw.push_clip_rect((left, top), (right, bottom))
    for dx, label in reversed(list(ticks((x0 + x1) / 2, x1 - x0, width, 60))):
        if not 3 <= dx <= width - 3:
            continue
        x, text = left + dx, label + unit
        draw.add_line((x, bottom - 6), (x, bottom), ink)
        half = imgui.calc_text_size(text).x / 2
        if height >= 48 and left + 4 < x - half and x + half < free:
            _tick_label(draw, colors, text, x, bottom - 15, 0.5)
            free, unit = x - half - 14, ""
    unit = panel.state.suffix
    # Steps of a fifth of what the name and the lower axis leave free show at least two values.
    apart = max(40, min(60, (height - 65) / 5))
    for dy, label in reversed(list(ticks((y0 + y1) / 2, y1 - y0, height, apart))):
        if not 3 <= dy <= height - 3:
            continue
        y, text = bottom - dy, label + unit
        draw.add_line((left, y), (left + 6, y), ink)
        # Clear of the name line above and of the values of the other axis below.
        if top + 33 < y < bottom - 32 and imgui.calc_text_size(text).x < width / 4:
            _tick_label(draw, colors, text, left + 9, y)
            unit = ""
    draw.pop_clip_rect()


def _half(text):
    """Half of the width and of the height of a label with its plate."""
    size = imgui.calc_text_size(typeset(text))
    return size.x / 2 + 3, size.y / 2 + 1


def _numbered(step, low, high, apart, along):
    """The values that get a number, as text, and half of the size of each of these texts.

    Every line of a grid has a number, or every second, fifth or tenth. They keep `apart` pixels
    from one to the next `along` their edge on the canvas. One number alone would be no scale,
    so rather the first and the last line have one.
    """
    values = multiples(step, low, high)
    texts = [tick_label(value, step) for value in values]
    sizes = np.array([_half(text) for text in texts]).reshape(-1, 2)
    room = ((2 * sizes.max(axis=0, initial=0) + (16, 6)) / np.maximum(abs(along), 1e-9)).min()
    first = round(values[0] / step) if values else 0
    chosen = [0, len(values) - 1] if (len(values) - 1) * apart >= room else [-1][: len(values)]
    for n in (1, 2, 5, 10):
        some = range(-first % n, len(values), n)
        if n * apart >= room and len(some) > 1:
            chosen = list(some)
            break
    texts = [texts[i] for i in chosen]
    # As short as these allow. The lines between them can need one more digit.
    while texts and all("." in text and "e" not in text and text[-1] in ".0" for text in texts):
        texts = [text[:-1] for text in texts]
    sizes = np.array([_half(text) for text in texts]).reshape(-1, 2)
    return np.array(values)[chosen], texts, sizes


def box_axes(draw, panel, edges, middle, steps, lit):
    """Name each axis of a box beside an edge, and put a scale there if the box has a grid.

    An edge is a name, the values at its ends, their places on the canvas and the place where a
    line of the grid comes from that ends at its start. No text covers another one. An axis that
    points at the viewer has its name at a corner. The one that is `lit` is bright. Return the
    two corners of a rectangle around each name, in which a pointer means this axis.
    """
    left, top, width, height = panel.subplot.viewport.rect
    # The name of the view and its readings have the first line for themselves.
    first = top + (1 if height < SLIM else 28)
    colors, unit = panel.colors, panel.state.suffix.strip()
    taken, names, scales, edges = [], {}, [], list(edges)

    def write(text, ink, centers):
        """At the first of these places that no other text has. All of it stays in the view."""
        wide, tall = _half(text)
        for x, y in centers:
            # Rounded, or the middle of the view would jump from one pixel to the next and back.
            x = round(min(max(x, left + 1 + wide), left + width - 1 - wide), 3)
            y = round(min(max(y, first + tall), top + height - 1 - tall), 3)
            if all(abs(x - u) >= wide + w or abs(y - v) >= tall + h for u, v, w, h in taken):
                taken.append((x, y, wide + 8, tall))
                _tick_label(draw, colors, text, x, y, 0.5, ink)
                return (x - wide - 3, y - tall - 5), (x + wide + 3, y + tall + 5)
        return None

    draw.push_clip_rect((left, top), (left + width, top + height))
    lengths = [math.dist(*edge[2].tolist()) for edge in edges]
    for axis in sorted(range(3), key=lambda i: lengths[i] < 24):
        name, (low, high), ends, inside = edges[axis]
        if steps is not None and unit:
            name = f"{name} ({unit})"
        half, ink = np.array(_half(name)), colors.bright if axis == lit else colors.text
        others = [i for i in range(3) if i != axis and lengths[i] >= 24]
        others = np.concatenate([edges[i][2] for i in others] or [ends])
        (start, stop), length = ends, lengths[axis]
        if length < 24:  # it points at the viewer. Where the other two meet, or at any corner
            apart = np.linalg.norm(others[:, None] - others, axis=2)
            corners = others[np.argsort(np.sort(apart)[:, 1].round(3), kind="stable")]
            # The opposite one comes next, as the names of the other two can be at their ends.
            corners = np.concatenate((corners[:1], 2 * middle - corners[:1], corners[2:]))
            ways = corners - middle
            ways /= np.maximum(1, np.linalg.norm(ways, axis=1, keepdims=True))
            spots = corners + ways * (6 + abs(ways) @ half)[:, None]
            names[axis] = write(name, ink, spots.tolist())
            continue
        along = (stop - start) / length
        out = np.array([along[1], -along[0]])
        out *= math.copysign(1, out @ (start + stop - 2 * middle))
        beyond, centers = 6, ends[:0]
        if steps is not None:
            # A tick goes on where a line of the grid ends, unless that leads along the edge.
            tick = (start - inside) / max(1, math.dist(start, inside))
            tick = 5 * (tick if tick @ out > 0.4 else out)
            pixels, step = length / (high - low), steps[axis]
            values, texts, sizes = _numbered(step, low, high, step * pixels, along)
            places = start + np.outer((values - low) * pixels, along)
            centers = places + tick + out * (2 + sizes @ abs(out))[:, None]
            scales += zip(texts, places.tolist(), (places + tick).tolist(), centers.tolist())
            beyond = (
                3 + tick @ out + 2 * sizes.max(axis=0, initial=0) @ abs(out) + 8 * abs(out[0])
            )
        # Beside the middle of the edge, or beyond the end that no other shares and clear of the
        # last number. An upright edge with numbers has its name rather there.
        beside = ((start + stop) / 2 + out * (beyond + abs(out) @ half)).tolist()
        apart = np.linalg.norm(ends[:, None] - others, axis=2).min(axis=1).round()
        free, other = ends[np.lexsort((ends[:, 1], -apart))]  # or else beyond the upper one
        if free[1] > other[1]:
            y = centers[:, 1].max(initial=free[1] + 5 - half[1]) + 2 * half[1]
        else:
            y = centers[:, 1].min(initial=free[1] - 5 + half[1]) - 2 * half[1]
        end = float(free[0] + math.copysign(7 + half[0], out[0])), float(y)
        upright = steps is not None and abs(along[0]) < 0.1
        names[axis] = write(name, ink, (end, beside) if upright else (beside, end))
    for text, place, tip, center in scales:
        if write(text, colors.hint, [center]):
            draw.add_line(place, tip, u32(colors.muted))
    draw.pop_clip_rect()
    return {axis: place for axis, place in names.items() if place is not None}


def stem(draw, panel, point, foot):
    """From a pointed sample down to the floor of its box."""
    left, top, width, height = panel.subplot.viewport.rect
    draw.push_clip_rect((left, top), (left + width, top + height))
    draw.add_line(tuple(point), tuple(foot), u32(panel.colors.bright, 0.5))
    draw.pop_clip_rect()


def amplitude_bar(draw, panel, row=None):
    """The bar of a round value, in the corner or at the height of the `row` pointed at.

    In the corner it is always there and keeps quiet, unless somebody chose its range.
    """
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
    text = f"{tick_label(distance, distance)} {panel.value_unit}".rstrip()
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
    ink = _scale_ink(panel) if row is None else panel.colors.bright
    scale_bar(draw, (x, y - length), (x, y), panel.colors, ink)
    x, y = x + 8, y - (length + size.y) / 2
    plate(draw, x, y, size, panel.colors)
    draw.add_text((x, y), u32(ink), text)


def beyond(draw, panel, layer, window):
    """Mark along the upper and the lower edge where a line leaves the plot."""
    left, top, width, height = panel.subplot.viewport.rect
    for spans, y in zip(layer.beyond(), (top, top + height - OUT)):
        ends = panel.x(spans, window).clip(left, left + width)
        for start, end in ends[ends[:, 1] > ends[:, 0]].tolist():
            low, high = (start, y), (max(end, start + 2), y + OUT)
            draw.add_rect_filled(low, high, u32(panel.colors.text))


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
    if (y := picked_label(panel)) is not None:
        _row_label(draw, panel, row, y, colors.bright)
    draw.pop_clip_rect()


def picked_label(panel):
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
    rows = list(range(0, count, every)) if panel.axis is None else []
    if pointed is not None:
        rows.insert(0, pointed)
    # The selected row has a label of its own.
    own = None if panel.picked_row is None else picked_label(panel)
    taken = [] if own is None else [own]
    draw.push_clip_rect((left, top), (left + width, top + height))
    for row in rows:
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
        else:  # a line over an image or over ticks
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


def time_marks(panels, window, epoch, color, span, pointer, hovered):
    """Align what belongs to a time across the visible time plots: the cursor, the pointer, the
    ends of the selected `epoch` in the `color` of its band and the measured `span`.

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
        marks = [(t, u32(color, 0.8)) for t in edges]
        if panel.primary.fills:  # no shade shows through, and the colors would hide the edges
            marks = [(t, u32(color)) for t in edges]
            for x in (math.floor(panel.x(t, window)) for t in edges):
                if left <= x <= left + width:
                    rule(x - 1, u32(colors.surface, 0.6), 3)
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
