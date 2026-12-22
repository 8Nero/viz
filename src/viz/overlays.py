"""Draw screen-space guides and inspection using the visible data."""

import math
from functools import partial

import numpy as np
from imgui_bundle import imgui

from .scales import duration, nice_distance, ticks
from .theme import u32

LABEL = 10, 7  # where a view's name starts, from its top-left corner
PLATE = 0.95  # opacity behind a label. At 0.8 white video turned the plate mid grey
TIME_BAR = 34  # room the time scale takes above the bottom of the last plot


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


def marker(draw, point, colors, radius=5):
    draw.add_circle_filled(point, radius + 2, u32(colors.surface))
    draw.add_circle_filled(point, radius, u32(colors.accent))


def _line_distance(points, mouse):
    """Squared distance to the closest displayed segment, including sparse lines."""
    relative = points - mouse
    delta = np.diff(points, axis=0)
    norm = np.sum(delta * delta, axis=1)
    along = -np.sum(relative[:-1] * delta, axis=1) / np.maximum(norm, 1e-20)
    nearest = relative[:-1] + np.clip(along, 0, 1)[:, None] * delta
    d2 = np.sum(nearest * nearest, axis=1)
    # Singletons and samples either side of a gap may have no valid segment.
    point_d2 = np.sum(relative * relative, axis=1)
    return min(np.nanmin(d2, initial=np.inf), np.nanmin(point_d2, initial=np.inf))


def _tick_label(draw, colors, text, x, y, align=0):
    """Small, backed labels inside the viewport. Never change the camera or docks."""
    size = imgui.calc_text_size(text)
    x, y = round(x - align * size.x), round(y - size.y / 2)
    # A highlighted trace can cross a one-letter channel ID.
    draw.add_rect_filled(
        (x - 3, y - 1), (x + size.x + 3, y + size.y + 1), u32(colors.surface), 3
    )
    draw.add_text((x, y), u32(colors.text), text)


def box(draw, panel, center, span, *, time=False, labels=True):
    """Frame the existing plot and put inward ticks on its data axes."""
    left, top, width, height = panel.subplot.viewport.rect
    if width < 8 or height < 8:
        return
    right, bottom = left + width, top + height
    colors = panel.colors
    ink = u32(colors.muted)
    draw.push_clip_rect((left, top), (right, bottom))
    draw.add_rect((left, top), (right, bottom), ink)
    suffix = " s" if time else ""
    last = left + 4
    for dx, label in ticks(center, span, width, 76):
        x = left + dx
        if not 3 <= dx <= width - 3:
            continue
        draw.add_line((x, bottom - 6), (x, bottom), ink)
        text = label + suffix
        half = imgui.calc_text_size(text).x / 2
        if labels and height >= 48 and last < x - half and x + half < right - 4:
            _tick_label(draw, colors, text, x, bottom - 15, 0.5)
            last = x + half + 14

    unit = ""
    if not time:
        low, high = panel.subplot.y_range
        marks = ticks((low + high) / 2, high - low, height, 40)
    elif panel.has_trace and len(panel.labels) == 1:
        scale = panel.scale.row(panel.data_order[0])
        marks = ticks(scale.center, scale.spacing, height, 40)
        unit = panel.value_unit
    elif panel.primary.enabled and (
        panel.has_trace or panel.heatmap or panel.track.kind == "events"
    ):
        # Row offsets identify channels. Amplitudes may have independent fits.
        row_height = height / len(panel.labels)
        stride = max(1, math.ceil(32 / row_height))
        marks = (
            (
                height - (i + 0.5) * row_height,
                panel.track.column_names[panel.order[i]]
                if panel.track.is_frame
                else str(panel.labels[i]),
            )
            for i in range(0, len(panel.labels), stride)
        )
    else:
        marks = ()
    for dy, label in marks:
        y = bottom - dy
        if not 3 <= dy <= height - 3:
            continue
        draw.add_line((left, y), (left + 6, y), ink)
        if unit:
            label += f" {unit}"
        if top + 33 < y < bottom - (32 if labels else 10) and (
            imgui.calc_text_size(label).x < width / 4
        ):
            _tick_label(draw, colors, label, left + 9, y)
    draw.pop_clip_rect()


def amplitude_bar(panel, draw, rect, lift, row=None):
    """Keep the shared bar in the corner. Only Shift brings it to a channel."""
    left, top, width, height = rect
    count = len(panel.labels)
    if row is None and count > 1 and panel.scale.independent:
        return  # There is no common amplitude across independently fitted channels.
    scale = panel.scale.row(panel.data_order[0 if row is None else row])
    row_height = height / count
    limit = min(80, 0.3 * height, max(24, 0.75 * row_height))
    if row is None:
        limit = min(limit, height - 31 - lift)
    if limit < 12 or not scale._fitted:
        return
    distance, length = scale.bar(row_height, limit)
    text = f"{distance:g} {panel.value_unit}"
    size = imgui.calc_text_size(text)
    if size.x + 42 > width:
        return
    x = math.floor(left + width - max(46, size.x + 26))
    y = top + height - 19 - lift
    if row is not None:
        mid = top + (row + 0.5) * row_height
        y = min(top + height - 10, max(top + length + 10, mid + length / 2))
        # Move sideways to clear the corner tools and time bar. Keep the
        # vertical position tied to the channel, even at the bottom edge.
        if y - length < top + 30:
            x -= 100
        elif lift and y > top + height - lift - 10:
            x -= min(200, 0.15 * width) + 24
        x = max(left + 10, x)
    scale_bar(draw, (x, y - length), (x, y), panel.colors)
    x, y = x + 8, y - (length + size.y) / 2
    plate(draw, x, y, size, panel.colors)
    draw.add_text((x, y), u32(panel.colors.bright), text)


def inspect_panel(panel, hover, window, hit=None):
    """Transient inspection graphics share the displayed window and row order."""
    t, row, cell = hover
    draw = imgui.get_background_draw_list()
    left, top, width, height = panel.subplot.viewport.rect
    dy = height / len(panel.labels)
    mid = top + (row + 0.5) * dy
    mouse = imgui.get_io().mouse_pos
    ink = u32(panel.colors.accent)

    def x(time):
        return left + width * (0.5 + (time - window.center) / window.span)

    draw.push_clip_rect((left, top), (left + width, top + height))
    if panel.track.kind == "intervals":
        if hit:
            layer, i = hit
            a, b = layer.edges_at(i)
            x0, x1 = map(x, layer.track.support[i])
            draw.add_rect(
                (x0, top + a * height),
                (max(x0 + 2, x1), top + b * height),
                u32(panel.colors.bright),
                thickness=2,
            )
            details = layer.track.interval_details(i)
            imgui.set_tooltip(f"{layer.name}  ·  {t:.5f} s\n{details}")
        draw.pop_clip_rect()
        return
    samples = panel.samples_at(t, row)
    focus = event = None
    if samples:
        lines = {layer: layer.screen_row(row, window) for layer in samples}
        focus = next(iter(lines))
        if len(lines) > 1:
            focus = min(lines, key=lambda line: _line_distance(lines[line], tuple(mouse)))
        if len(panel.labels) > 1 or len(lines) > 1:
            veil = u32(panel.colors.surface, panel.colors.veil)
            draw.add_rect_filled((left, top), (left + width, top + height), veil)
        focus.highlight(draw, row, lines[focus])
        time, value = samples[focus]
        scale = panel.scale.row(panel.data_order[row])
        marker(draw, (x(time), scale.screen_y(value, mid, dy)), panel.colors)
    elif panel.primary.enabled and (panel.heatmap or panel.track.kind == "events"):
        y0, y1 = mid - dy / 2, mid + dy / 2
        draw.add_rect_filled((left, y0), (left + width, y1), u32(panel.colors.accent, 0.06))
        if cell is not None:
            i, _ = cell
            x0, x1 = map(x, panel.heatmap.data.bounds[i])
            # Frame the cell from outside, so that a narrow one still shows its color.
            x1 = max(x0 + 1, x1)
            y0, y1 = max(top + 1, y0 - 1), min(top + height - 1, y1 + 1)
            draw.add_rect((x0 - 2, y0), (x1 + 2, y1), ink, thickness=2)
        elif panel.track.kind == "events" and panel.primary.data is not None:
            event = panel.track.event_at(
                panel.primary.data, t, panel.order[row], window.bounds, 6 * window.pixel
            )
            if event is not None:
                half = panel.primary.tick / 2 + 3
                draw.add_line((x(event), mid - half), (x(event), mid + half), ink, 5)
    draw.pop_clip_rect()
    imgui.set_tooltip(panel.describe_hover(hover, samples, focus, event))


def time_bar_host(panels, scales):
    """Use the lowest data plot, falling back to the last interval panel."""
    if not scales or not panels:
        return None
    host = next((p for p in reversed(panels) if p.track.kind != "intervals"), panels[-1])
    _, _, width, height = host.subplot.viewport.rect
    return host if 0.15 * width >= 24 and height >= 44 else None


def _time_bar(draw, rect, span, colors):
    """A horizontal bar of a round duration in the bottom-right corner."""
    left, top, width, height = rect
    limit = min(200, 0.15 * width)
    seconds = nice_distance(span * limit / width)
    length = seconds / span * width
    text = duration(seconds)
    size = imgui.calc_text_size(text)
    x1 = math.floor(left + width - 18)
    x0 = x1 - length
    y = math.floor(top + height - 29)
    label = min((x0 + x1 - size.x) / 2, x1 - size.x)
    scale_bar(draw, (x0, y), (x1, y), colors)
    plate(draw, label, y + 6, size, colors)
    draw.add_text((label, y + 6), u32(colors.bright), text)


def draw_rule(draw, top, bottom, x, color, width=1):
    """A filled pixel column, which stays crisp at any display scale."""
    draw.add_rect_filled((x, top), (x + width, bottom), color)


def timeline(panels, offset, center, span, loop, host, pointer, axes):
    """Align the cursor, loop, pointer and time scale across the visible time plots."""
    if not panels:
        return
    draw = imgui.get_background_draw_list()
    colors = panels[0].colors
    for panel in panels:
        left, top, width, height = panel.subplot.viewport.rect
        if width <= 0 or height <= 4:
            continue
        mid = math.floor(left + width / 2)
        rule = partial(draw_rule, draw, top + 2, top + height - 2)
        for bound in loop or ():
            x = math.floor(left + width / 2 + (bound - center) * width / span)
            if left <= x <= left + width:
                rule(x, u32(colors.accent, 0.5))
        if pointer is not None:
            rule(math.floor(pointer), u32(colors.muted, 0.6))
        if panel.heatmap is not None:
            # Set the cursor off from pale cells. On lines, events and bands this edge would
            # hide a spike or a short epoch.
            bottom = top + height - max(2, panel.strips)
            draw_rule(draw, top + 2, bottom, mid - 1, u32(colors.surface), width=3)
        rule(mid, u32(colors.accent))
        if panel.track.kind == "events":
            panel.primary.over_cursor(draw, offset, mid)
        if axes:
            box(draw, panel, center, span, time=True, labels=panel is panels[-1])
    if host is not None:
        left, top, width, height = host.subplot.viewport.rect
        _time_bar(draw, (left, top, width, height - host.strips), span, colors)
