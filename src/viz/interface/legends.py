"""The name line in the corner of each plot: layers, what their colors mean, live readings."""

import math
from time import perf_counter
from typing import NamedTuple

import numpy as np
from imgui_bundle import imgui

from ..layout import LOW
from ..style.coloring import TIME, VALUE
from ..style.overlays import PLATE, corner, picked_label
from ..style.scales import between, grouped, lasting, within
from ..style.theme import pack, u32
from ..style.widgets import FONT_SIZE, NAME, SHORT_LIST, TOOLS_WIDTH, text_width, typeset

MIN_HEIGHT = 112  # a lower plot of intervals has no room for its colors
REST = 0.5  # seconds on a name until it says what it is for


class Run(NamedTuple):
    """A piece of the name line: a word or a number, a mark before it, or a mark alone."""

    text: str
    ink: str = ""
    gap: int = 14  # room after it
    bold: bool = False
    tied: bool = False  # says nothing without the run after it
    spare: float = 0.0  # more room after it, so that a shorter number moves nothing
    mark: tuple = (0, None)  # pixels for a mark before it, and what draws that
    # A click inspects this view, changes the colors of this layer or the input of this probe.
    target: object = None


def _quantity(text, unit, ink, gap=14, spare=0.0):
    """A number and its unit."""
    if not unit:
        return [Run(text, ink, gap, spare=spare)]
    return [Run(text, ink, 5, tied=True), Run(unit, "", gap, spare=spare)]


class Legends:
    """Draw over the plots and report clicks on names and color keys to the controls."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = controls.viewer
        self._rest = None, 0.0  # the name under the pointer and since when
        self._pointed = None  # the name under the pointer in this draw

    @property
    def colors(self):
        return self.ui.colors

    def _lit(self, view):
        """Whether the name is bright: under the pointer, or clicked last."""
        return view is self.ui.hovered or view is self.viewer.focused

    def settle(self):
        """Notice after all names are drawn on which one the pointer rests."""
        if self._pointed != self._rest[0]:
            self._rest = self._pointed, perf_counter()
        self._pointed = None

    def draw(self, view, hover):
        """Write the name line. Return whether the pointer is where a click on it does something."""
        left, top, width, height = view.subplot.viewport.rect
        x, y = corner(view)
        tools = self.ui.shown and view is self.ui.hovered
        right = max(x, left + width - (TOOLS_WIDTH if tools else 8))
        imgui.push_font(None, NAME)
        name, *more = self._runs(view, hover, right - x)
        if view in self.viewer.probe_views and view.places.two:
            # Always there, so that nothing moves once the pointer brings the tools.
            lines = [name], self._fitting(more, left + width - 8 - x)
        else:
            lines = ([name, *self._fitting(more, right - x - self._width(name) - name.gap)],)
        draw, over = imgui.get_background_draw_list(), False
        for k, runs in enumerate(filter(None, lines)):
            edge = left + width if k else right
            draw.push_clip_rect((left, top), (edge, top + height))
            over |= self._write(draw, view, runs, x, y + k * (NAME + 5), edge, hover)
            draw.pop_clip_rect()
        imgui.pop_font()
        return over

    def _width(self, run):
        return run.mark[0] + self.ui.widgets.width(run.text, run.bold)

    def _write(self, draw, view, runs, x, y, right, hover):
        """Put these runs on one plate, with the upper edge of their text at `y`."""
        middle, over = y + NAME / 2, False
        widths = [self._width(run) for run in runs]
        extent = (
            sum(size + run.gap + run.spare for size, run in zip(widths, runs)) - runs[-1].gap
        )
        low, high = (x - 6, middle - 10), (x + extent + 6, middle + 10)
        draw.add_rect_filled(low, high, u32(self.colors.surface, PLATE), 3)
        view.line_end = high[0]
        for run, size in zip(runs, widths):
            room, paint = run.mark
            if paint is not None:
                paint(draw, x, middle)
            if run.text:
                with self.ui.widgets.font(run.bold):
                    draw.add_text(
                        (x + room, y), u32(run.ink or self.colors.hint), typeset(run.text)
                    )
            if hover is not None and run.target is not None and self.ui.shown:
                place = x, min(x + size + run.gap, high[0], right), middle
                over |= self._hit(view, run.target, *place)
            x += size + run.gap + run.spare
        return over

    def _runs(self, view, hover, room):
        """The name, what its colors mean, the reading and what else lies in the view."""
        ink = self.colors.bright if self._lit(view) else self.colors.text
        if view not in self.viewer.panels:
            runs = [Run(view.name, ink, 10, True, target=view), *self.readings(view, hover)]
            several = view in self.viewer.probe_views and len(view.inputs) > 1
            if several and len(runs) == 1 and view.shown:
                # The contacts lie in the same places whatever they show.
                runs.append(Run(view.shown.name, target=view.link))
            return runs
        primary, readings = view.primary, self.readings(view, hover)
        if not primary.enabled:
            ink = self.colors.hint
        others = []
        if view.state is None:
            for layer in view.time_layers:
                if layer.visible and layer is not primary:
                    others.append(layer)
        intervals = view.track.kind == "intervals"
        if intervals and view.subplot.viewport.rect[3] < MIN_HEIGHT:
            key = others = ()
        elif intervals and others:
            key = ()
        else:
            key = self._key(view, hover)
        runs = [Run(view.name, ink, 10, True, target=view)]
        if view is self.viewer._editing:
            runs.append(Run("editing", self.colors.bright))
        extent = sum(self._width(run) + run.gap for run in (*runs, *key))
        if extent - 14 <= room:  # a part of the colors explains nothing
            runs += key
        runs += readings
        # Bands come after the data.
        for layer in sorted(others, key=lambda layer: layer.track.kind == "intervals"):
            runs[-1] = runs[-1]._replace(gap=14)
            runs += self._layer(view, layer)
        while not runs[-1].text and runs[-1].mark[1] is None:
            runs.pop()  # nothing comes after the room of this value
        return runs

    def _layer(self, panel, layer):
        """Another input in this view, in its color, with its value or its label."""
        c, bands = self.colors, layer.track.kind == "intervals"
        if not bands:
            colors = ()
            if layer.color is None:  # only a line that follows its values has several
                colors = layer.paint.map.strip(3) if layer.by_value else layer.paint.table
            told = self._number(panel, layer, self._values(layer))
            ink = c.text if layer.color is None else layer.color
        else:
            t = self.ui.pointer
            i, ink = None if t is None else layer.active(t), c.text
            colors, groups = layer.key(i), layer.track.groups
            told = [Run(groups.names[layer.data.codes[i]])] if i is not None and groups else ()
        mark = self._bands(colors) if len(colors) else (0, None)
        gap = 7 if told else 14
        return [Run(layer.name, ink, gap, True, mark=mark, target=layer.owner), *told]

    def _key(self, panel, hover):
        """What the colors of this view mean, unless one of its rows is told instead."""
        layer, paint = panel.primary, panel.paint
        target = None if paint.map is None else layer
        if panel.track.kind == "intervals":
            return self._labels(panel) if layer.enabled else ()
        by_label = panel.state is None and paint.swatches is not None
        if not (layer.visible or panel.state) or (panel.areas and not by_label):
            return ()
        if panel.has_rows and not layer.fills and panel.state is None:
            low = panel.subplot.viewport.rect[3] < LOW  # where pointing at the key hits a row
            if low or self._row(panel, hover) is not None:
                return ()
        if not paint.keyed:
            return ()
        if by_label:
            return [Run(paint.by, target=target)]
        strip = Run("", mark=self._gradient(paint.map, self._mark(panel, hover)), target=target)
        if not panel.heatmap or paint.limits is None:
            return [strip]
        # The values at its ends, bright if they are not those of the whole session.
        low, high = paint.limits
        ink = self.colors.bright if VALUE in panel.chosen.limits else self.colors.text
        ends = (within(end, high - low) for end in (low, high))
        first, last = (Run(text, ink, 6, tied=True, target=target) for text in ends)
        unit = [Run(panel.value_unit, gap=14, target=target)] if panel.value_unit else []
        last = last._replace(gap=5 if unit else 14, tied=bool(unit))
        return [first, strip._replace(gap=6), last, *unit]

    def readings(self, view, hover):
        """What the name line tells: a note, a value under the pointer or what is selected."""
        if note := self.ui.note(view):
            return [Run(note, self.colors.bright, bold=True)]
        if view.late:
            return [Run("reading")]
        if view in self.viewer.probe_views:
            told = self._contact(view, hover)
        elif view not in self.viewer.panels:
            told = self._frame(view)
        elif view.state is not None:
            told = self._sample(view, hover)
        elif not view.primary.enabled:
            told = ()
        elif view.areas:
            told = self._states(view, hover)
        elif view.heatmap and view.axis is not None:
            told = self._place(view, hover)
        elif view.track.kind == "trace":
            told = self._value(view, hover)
        else:
            told = self._item(view, hover)
        return list(told)

    def _values(self, layer):
        """All rows of a trace or an image at the time under the pointer, wherever that is.

        None without one, so that no number changes in a plot that nobody asks.
        """
        t = self.ui.pointer
        return None if t is None else layer.values_at(t)

    def _row(self, panel, hover):
        """The row that the line tells about: the pointed or the selected one, or None.

        Without a value to tell, the label at the row itself is enough for a selected channel.
        """
        if hover is not None and hover.row is not None:
            return hover.row
        row = panel.picked_row
        if row is None or self.ui.pointer is not None or panel.areas:
            return row
        labeled = panel.track.kind == "trace" and picked_label(panel) is not None
        return None if labeled else row

    def _value(self, panel, hover):
        """A trace, or the pointed or selected column of a frame."""
        c, row = self.colors, 0
        if panel.has_rows:
            row = self._row(panel, hover)
            if row is None:
                return
            yield Run(panel.track.row_names[panel.order[row]], c.bright, 10, True)
        yield from self._number(panel, panel.primary, self._values(panel.primary), row)

    def _number(self, panel, layer, values, row=0):
        """The value of a row with its unit, and room for the longest one of its row in view.

        Without a value only the room is left, so that the names after it stay in place.
        """
        data, own = layer.data, layer is panel.primary
        if data is None:
            return []
        known = values is not None and np.isfinite(values[row])
        low, high = (end[panel.rows.loaded[row] if own else 0] for end in data.extent)
        unit = panel.value_unit
        if not own:  # on an image the line lies on the scale of the rows, not of their values
            unit = layer.owner.unit or (panel.axis if panel.heatmap else panel).unit
        texts = [
            panel.write_live(x, panel.order[row]) if own else within(x, high - low)
            for x in (*([values[row]] if known else ()), low, high)
            if np.isfinite(x)
        ]
        sizes = [*map(text_width, texts)]
        if known:
            spare = max(sizes) - sizes[0]
            return _quantity(texts[0], unit, self.colors.text, spare=spare)
        room = max(sizes, default=0) + (5 + text_width(unit) if unit else 0)
        return [Run("", spare=room)] if sizes else []

    def _item(self, view, hover):
        """The unit, the event or the interval under the pointer, or the selected one."""
        c = self.colors
        i = view.told if hover is None or hover.item is None else hover.item
        if i is None:
            return
        if view.track.kind == "intervals":
            start, end = view.track.support[i]
            yield Run(view.row_name(i), c.bright, 10, True)
            yield from _quantity(*lasting(end - start).split(), c.text)
        elif not view.has_rows:
            yield Run(grouped(i), c.bright, bold=True)
        else:
            yield Run(view.row_name(i), c.bright, 10, True)
            for name in dict.fromkeys((view.sort_field, view.follows("rows"), "rate")):
                field = view.fields.get(name)
                if field is not None and field.kind != "array" and (text := field.text(i)):
                    yield Run(name, gap=5, tied=True)
                    yield from _quantity(text, field.unit, c.text, 10)

    def _sample(self, view, hover):
        """The columns of a path, if it had a choice, or their values at a pointed sample."""
        c, state = self.colors, view.state
        names = state.axes
        if hover is None or hover.cell is None:
            if len(view.track.state_columns) > len(names):
                yield Run(", ".join(names))
            return
        for name, value, span in zip(names, hover.cell, state.spans):
            yield Run(name, gap=5, tied=True)
            yield from _quantity(within(value, span), state.suffix.strip(), c.text, 10)

    def _frame(self, view):
        """The frame on display, while a video is pointed at or was clicked last."""
        if not self._lit(view) or view.graphic is None or not view.graphic.visible:
            return
        yield Run("frame", gap=5, tied=True)
        text, last = grouped(view.index), grouped(len(view.video.t) - 1)
        yield Run(text, self.colors.text, spare=text_width(last) - text_width(text))

    def _contact(self, view, hover):
        """How many contacts a box would keep, else the one under the pointer or selected."""
        if view.trial is not None:
            yield Run(f"{grouped(int(view.trial.sum()))} of {grouped(view.count)}")
            return
        i = view.picked if hover is None or hover.item is None else hover.item
        if i is not None:
            yield Run(view.row_name(i), self.colors.bright, 10, True)
            yield from _quantity(f"{view.link.xy[i, 1]:g}", "µm", self.colors.text)
            for name, text in view.rows_at(i):
                yield Run(name, gap=5, tied=True)
                yield Run(text, self.colors.text, 10)

    def point(self, target, text):
        """Show a hand on what takes a click, and tell what that does once the pointer rests."""
        imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
        self._pointed = target
        if self._rest[0] == target and perf_counter() - self._rest[1] > REST:
            imgui.set_tooltip(text)

    def _hit(self, view, target, left, right, middle):
        """Take clicks and show a tooltip if the pointer is on this piece. Return whether it is."""
        mx, my = imgui.get_io().mouse_pos
        if not (left <= mx < right and abs(my - middle) <= 10):
            return False
        if view in self.viewer.probe_views and target is view.link:
            self.point(target, "Click to show another input")
            if imgui.is_mouse_clicked(0):
                self.ui.pickers.open_inputs(view, (left, middle - 11, 0, 22))
            return True
        if target is not view and target is view.primary:
            imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
            self._color_key(view, left, middle)
            return True
        self.point(target, "Click to inspect, drag to move")
        if imgui.is_mouse_clicked(0):
            self.ui.moving.take(self.ui.hovered, target)
        elif imgui.is_mouse_clicked(1):
            self.ui.menus.open(target)
        return True

    def _mark(self, panel, hover):
        """Where the cell under the pointer lies along the colors of an image, and its color."""
        if not panel.heatmap or hover is None or hover.cell is None:
            return None
        paint = panel.primary.paint
        cmap, at = paint.map, paint.fraction(panel.primary.data.values[hover.cell])
        row = cmap.rows(at)
        if cmap.single:  # to its middle, since many values lie on the border of two colors
            at = (row + 0.5) / len(cmap.table)
        return at, u32(cmap.table[row])

    def _states(self, panel, hover):
        """Each stacked share with its color and its value, or the room of one."""
        c, values, lit = self.colors, self._values(panel.primary), self._row(panel, hover)
        paint = panel.primary.paint
        target = None if paint.map is None else panel.primary  # one color has nothing to offer
        for row, i in enumerate(panel.order):
            name, chip = panel.track.row_names[i], paint.table[i]
            shown = values is not None and np.isfinite(values[row])
            words = {"bold": row == lit, "target": target}
            ink, mark = c.bright if row == lit else c.text, self._chip(chip)
            yield Run(name, ink, 5, tied=shown, mark=mark, **words)
            if shown:
                ink = c.bright if row == lit else c.hint
                yield Run(panel.write_live(values[row], i), ink, **words)
            else:
                yield Run("", spare=text_width(panel.write_live(0.0, i)))

    def _place(self, panel, hover):
        """The value under the pointer, or the most likely place on the scale at its time."""
        c, axis = self.colors, panel.axis
        row = hover and hover.row
        values = self._values(panel.primary)
        if values is None or not np.isfinite(values).any():
            return
        if row is None:
            if not panel.track.shares:
                return
            row = int(np.nanargmax(values))
            yield Run("most likely", gap=5, tied=True)
        step = (axis.high - axis.low) / len(values)
        digits = max(0, math.ceil(1 - math.log10(step)))
        yield Run(f"{float(panel.labels[row]):.{digits}f}", c.bright, 5, True, tied=True)
        yield Run(axis.unit, gap=10)
        yield from self._number(panel, panel.primary, values, row)

    def _fitting(self, runs, room):
        """The first runs that fit. No word stands without the value that it is for."""
        kept = []
        for run in runs:
            room -= self._width(run) + run.spare
            if room < 0:
                break
            room -= run.gap
            kept.append(run)
        while kept and kept[-1].tied:
            kept.pop()
        return kept

    def _scale_text(self, panel, layer):
        """What the colors of this layer mean, with the values at the ends of its map."""
        paint = layer.paint
        if panel.state is not None:
            if paint.by == TIME:
                return f"{TIME}  ·  {paint.map.name}  ·  from the oldest point to the newest"
            name, unit = paint.by, self.viewer.views[paint.by].value_unit
        elif paint.field is not None:
            name, unit = paint.by, paint.field.unit
        else:
            name, unit = layer.name, panel.value_unit
        parts = [name, paint.map.name]
        if paint.limits is not None:
            parts.append(f"{between(paint.limits)} {unit}".rstrip())
        return "  ·  ".join(parts)

    def _chip(self, color):
        """The color of a stacked state, before its name."""

        def paint(draw, x, y):
            draw.add_rect_filled((x, y - 4.5), (x + 9, y + 4.5), u32(color), 2)

        return 14, paint

    def _dot(self, draw, x, y, color, shown):
        """The color of a category. A hollow dot tells that the filter hides it."""
        if shown:
            draw.add_circle_filled((x, y), 4, u32(color))
        else:
            draw.add_circle((x, y), 3.5, u32(color))

    def _bands(self, colors):
        """The colors of a set of intervals before its name."""
        return 15, lambda draw, x, y: self._band_swatch(draw, colors, x + 1, y)

    def _band_swatch(self, draw, colors, x, y):
        """A small outlined piece of a band, split between several colors."""
        step = 9 / len(colors)
        for i, color in enumerate(colors):
            draw.add_rect_filled((x + i * step, y - 4), (x + (i + 1) * step, y + 5), u32(color))
        draw.add_rect((x - 1, y - 5), (x + 10, y + 6), u32(self.colors.muted))

    def _gradient(self, cmap, mark=None):
        """A small color map, with a line on the color of the cell under the pointer."""
        # Single colors are all there. Many of them share the width of ten.
        colors = pack(cmap.table if cmap.single else cmap.strip(10))
        step = min(5, 50 / len(colors))
        width = step * len(colors)

        def paint(draw, x, y):
            for i, color in enumerate(colors):
                left = x + step * i
                draw.add_rect_filled((left, y - 3), (left + step, y + 3), color)
            if mark is not None:
                place, color = x + width * mark[0], mark[1]
                # This one is always wide enough to be seen beside the line.
                draw.add_rect_filled((place - 2.5, y - 3), (place + 2.5, y + 3), color)
                draw.add_line((place, y - 6), (place, y + 6), u32(self.colors.bright), 1.5)

        return width, paint

    def _labels(self, panel):
        """The field that colors these intervals, with its labels or its ends."""
        paint, groups = panel.primary.paint, panel.track.groups
        if not paint.keyed:
            return []
        if paint.swatches is None:
            ends = _quantity(between(paint.limits), paint.field.unit, "", 8)
            strip = Run("", mark=self._gradient(paint.map))
            runs = [Run(paint.by, gap=8), *ends, strip]
            return [run._replace(target=panel) for run in runs]
        names = paint.field.groups[1]
        if len(names) > SHORT_LIST:
            return []
        runs = [Run(paint.by, gap=10)]
        # Colors can follow another field than the filter.
        filtered = groups is not None and groups.name == paint.by
        for i, (name, color) in enumerate(zip(names, paint.swatches)):
            shown = not filtered or groups.shown[i]

            def paint_dot(draw, x, y, color=color, shown=shown):
                self._dot(draw, x + 4, y, color, shown)

            runs.append(Run(name, self.colors.text if shown else "", mark=(12, paint_dot)))
        return [run._replace(target=panel) for run in runs]

    def _color_key(self, panel, left, middle):
        """Tell what the colors mean. A click offers others."""
        layer, more = panel.state or panel.primary, "Click to change the colors"
        paint = layer.paint
        if paint.swatches is None:
            imgui.set_tooltip(f"{typeset(self._scale_text(panel, layer))}\n{more}")
        else:
            self._label_tip(paint.by, paint.field.groups[1], paint.swatches, more)
        if imgui.is_mouse_clicked(0):
            self.ui.pickers.open_map(panel, (left, middle - 11, 0, 22))

    def _label_tip(self, title, names, swatches, more):
        """The labels of a field with their colors."""
        if imgui.begin_tooltip():
            imgui.text_disabled(title)
            for i, name in enumerate(names[:SHORT_LIST]):
                pos = imgui.get_cursor_screen_pos()
                draw, middle = imgui.get_window_draw_list(), pos.y + FONT_SIZE / 2
                self._dot(draw, pos.x + 4, middle, swatches[i], True)
                imgui.indent(14)
                imgui.text(name)
                imgui.unindent(14)
            if len(names) > SHORT_LIST:
                imgui.text_disabled(f"and {len(names) - SHORT_LIST} more")
            imgui.text_disabled(more)
            imgui.end_tooltip()
