"""The bar at the bottom and the session above it: when every input has its timestamps."""

import logging
import math
from typing import NamedTuple

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from ..data.loader import describe_error
from ..data.timestamps import Timestamps
from ..style.scales import bounded, counted, decimals, grouped, lasting, tick_step, visible_time
from ..style.theme import mix, u32
from ..style.widgets import FONT_SIZE, NAME, dragged, fit, text_width, typeset

logger = logging.getLogger(__name__)

BAR, ROW = 30, 24  # pixels of the bar, and of one row of the session
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]
SHORTEST = 0.001  # seconds of the session that zooming leaves on show
ROOM = 2  # windows in a part of the session that keeps all of the window on show
LIGHT = 0.13  # share of the bright color in what lies in the window


class Spot(NamedTuple):
    """What the pointer is on in the session."""

    name: str | None  # of the row
    time: float
    position: int | None = None  # of the event or interval there
    exact: bool = False  # whether this is the time of an event or an end


class Lane(NamedTuple):
    """Where the timestamps of one input are drawn, around the middle `y`."""

    name: str
    y: float
    height: int
    ground: object = None  # behind the row of the pointer and that of the chosen view


def _tall(rates):
    """The share of its row that a sampling rate fills, from 1 Hz or less up to 10 kHz."""
    return np.clip(0.25 + 0.75 * np.log10(np.maximum(rates, 1)) / 4, 0.25, 1)


def _steps(values):
    """Runs of equal values as their first column, the one after the last and the value.

    Those of 0 are left out.
    """
    first = np.flatnonzero(np.diff(values, prepend=-1))
    for start, stop, value in zip(
        first.tolist(), [*first[1:].tolist(), len(values)], values[first].tolist()
    ):
        if value:
            yield start, stop, value


class Timeline:
    """One row for each input. Folded, the bar keeps one of them."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = viewer = controls.viewer
        self.open = False
        # The part of the session on show, at first all of it.
        self.start = viewer.start
        self.length = self.whole = (viewer.stop - viewer.start) or 1.0
        self._kept = None  # the times that this part was last checked for
        self._away = False  # whether a zoom or a swipe here left them behind
        # A probe has no times.
        sources = {camera.name: camera.video for camera in viewer.cameras.values()}
        sources |= {panel.name: panel.track for panel in viewer.panels}
        ends = self.start, self.start + self.length
        self.stamps = {
            name: Timestamps(sources[name], *ends) for name in viewer.views if name in sources
        }
        rank = {"intervals": 0, "events": 1, "samples": 2}
        # The name of the input in the folded bar: the one that Tab or a click chose last.
        self.bar = min(self.stamps, key=lambda name: rank[self.stamps[name].kind], default=None)
        self._reads = {}  # futures of what became of the timestamps in files
        self._marks = {}  # what the row of an input shows, and what that depends on
        self._spot = None
        self._grip = None  # pixels from the pointer to the middle of the window in a drag

    def renew(self, view):
        """Count and draw the intervals of a view again, which are others now."""
        whole = self.viewer.start, self.viewer.start + self.whole
        stamps = self.stamps[view.name] = Timestamps(view.track, *whole)
        stamps.look(self.start, self.start + self.length)
        self._marks.pop(view.name, None)

    # Its state.

    def take(self, view):
        """Give the folded bar to an input. A probe has no times to show there."""
        if view.name in self.stamps:
            self.bar = view.name

    def shows(self, name):
        """Whether the timestamps of an input are on screen."""
        return self.ui.shown and (self.open or name == self.bar)

    def shows_picked(self, name):
        """Whether what is selected of an input stands out here, however it was selected.

        A row of samples has no marks.
        """
        return self.shows(name) and name in self.stamps and self.stamps[name].kind != "samples"

    def toggle(self):
        self.open = not self.open
        self.fit_size()

    def fit_size(self):
        """Take room for the rows, at most half of the window. The rest scrolls."""
        size = BAR + self.ui.editing.room if self.ui.shown else 0
        if self.open:
            half = int(self.viewer.figure.canvas.get_logical_size()[1]) // 2
            size += min(half, len(self.viewer.views) * ROW + 8)
        if size != self.ui.size:  # laying out the figure takes a while
            self.ui.size = size
            self.viewer._arrange()

    # The part of the session on show.

    @property
    def zoomed(self):
        return self.length < self.whole

    def show_all(self):
        self._show(self.viewer.start, self.whole)

    def zoom(self, factor):
        """Show more or less of the session around the pointer."""
        t = self._time_at(imgui.get_io().mouse_pos.x)
        length = min(self.whole, max(self.length * factor, SHORTEST))
        self._show(t - (t - self.start) / self.length * length, length)
        self._leave()

    def pan(self, pixels):
        self._show(self.start + pixels / self.width * self.length, self.length)
        self._leave()

    def _show(self, start, length):
        first = self.viewer.start
        self.start, self.length = max(first, min(start, first + self.whole - length)), length
        for stamps in self.stamps.values():
            stamps.look(self.start, self.start + length)

    @property
    def _target(self):
        """The times to keep on show: the window if there is room around it, else the cursor."""
        viewer = self.viewer
        if self.length < ROOM * viewer.span:
            return viewer.time, viewer.time
        low, high = viewer._window.bounds
        return max(low, viewer.start), min(high, viewer.start + self.whole)

    def _has(self, times):
        slack = 1e-9 * self.whole  # the last digits of a sum
        return self.start - slack <= times[0] and times[1] <= self.start + self.length + slack

    def _leave(self):
        """Stay at the part that a gesture chose until the window or the cursor moves."""
        self._kept = self._target
        self._away = not self._has(self._kept)

    def _follow(self):
        """Bring the window or the cursor back into the middle once it leaves the part on show.

        That part holds still while the pointer drags in it, because the time under the pointer
        would run away. During playback one can look elsewhere.
        """
        target = self._target
        if target == self._kept or self._grip is not None:
            return
        self._kept = target
        if self._has(target):
            self._away = False
        elif not (self._away and self.viewer.playing):
            self._show((sum(target) - self.length) / 2, self.length)
            self._away = False

    # Timestamps in files.

    def _fetch(self, name):
        """Runs on the worker. Return why it failed, or None."""
        try:
            self.stamps[name].read()
        except Exception as exc:
            logger.error("Could not read the times of %s", name, exc_info=exc)
            return describe_error(exc)

    def _read(self):
        """Ask for the timestamps of a row on show, after the window has got its data.

        One at a time, so that the reads of the window can go in between. Playback always has
        one of those under way, so this does not wait for a free worker.
        """
        loader = self.viewer.loader
        if loader.loaded is None or not all(read.done() for read in self._reads.values()):
            return
        for name, stamps in self.stamps.items():
            if not stamps.ready and name not in self._reads and self.shows(name):
                self._reads[name] = loader.worker.submit(self._fetch, name)
                return

    def _problem(self, name):
        read = self._reads.get(name)
        return read.result() if read is not None and read.done() else None

    # Places.

    def _x(self, t):
        return self.left + (t - self.start) / self.length * self.width

    def _time_at(self, x):
        share = min(1.0, max(0.0, (x - self.left) / self.width))
        return min(self.viewer.stop, self.start + share * self.length)

    def draw(self):
        self._read()
        ui, colors, size = self.ui, self.ui.colors, imgui.get_io().display_size
        flags = imgui.WindowFlags_
        height = ui.size - ui.editing.room
        self.right, self.bottom, self.top = size.x, size.y, size.y - height
        imgui.set_next_window_pos((0, self.top))
        imgui.set_next_window_size((size.x, height))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        rest = flags.no_move | flags.no_scrollbar | flags.no_scroll_with_mouse | flags.no_nav
        imgui.begin("##timeline", None, ui.window_flags | rest)
        imgui.pop_style_var()  # tooltips keep theirs
        # The bar has the speed and, with room, the window length below where a row counts.
        self._lengthy = size.x >= 560
        counts = [grouped(q.count) for q in self.stamps.values() if q.count is not None]
        widest = max(map(text_width, counts), default=0)
        self.left = 132 if size.x < 760 else 196
        self.width = int(size.x - self.left - 62 - max(44 + 64 * self._lengthy, widest + 8))
        self._spot = None
        self._follow()
        ui.widgets.rect(0, self.top, size.x, 1, colors.divider, 0)
        if self.width >= 40:
            if self.open:
                lanes = list(self._rows())
            else:
                lanes = [Lane(self.bar, self.bottom - BAR / 2, 12)] if self.bar else []
            self._strip()
            # In front of the list of rows, which is a window of its own.
            imgui.set_cursor_screen_pos((0, self.top))
            imgui.begin_child("##marks", (size.x, height), 0, flags.no_inputs)
            self._session(lanes)
            imgui.end_child()
        elif self.open:
            list(self._rows())
        with ui.widgets.font(size=NAME):
            self._bar(self.bottom - BAR / 2)
        imgui.end()
        if ui.editing.room:
            ui.editing.strip(self.top - ui.editing.room, size.x, self.left)
        if not imgui.is_mouse_down(0):
            self._grip = None  # only now, because the draw that lets go still needs it

    def _count(self, view):
        """How much an input has, with the word for it where there is room."""
        count = self.stamps[view.name].count
        if count is None:
            return ""
        noun = "frame" if view in self.viewer.cameras.values() else view.noun
        text, room = counted(count, noun), self.right - 62 - self.left - self.width - 8
        return text if text_width(text) <= room else grouped(count)

    def _rows(self):
        """The name, the count and the eye of each input. Yield where its times go."""
        viewer, colors, w = self.viewer, self.ui.colors, self.ui.widgets
        views, mouse = list(viewer.views.values()), imgui.get_io().mouse_pos
        height = self.bottom - BAR - self.top - 8
        rows = w.rows("##session", 0, self.top + 6, self.right, height, len(views), ROW, None)
        for i, y in rows:
            view = views[i]
            name, shown = view.name, viewer._shown(view)
            here = imgui.is_window_hovered() and y - ROW / 2 <= mouse.y < y + ROW / 2
            chosen, ground = view is viewer.focused, None
            if here or chosen:
                ground = mix(colors.surface, colors.hover, 0.7 if here else 0.45)
                w.rect(0, y - ROW / 2, self.right, ROW, ground, 0)
            if chosen:
                w.rect(0, y - ROW / 2 + 3, 3, ROW - 6, colors.bright, 0)
            timed = name in self.stamps
            if timed and self.width >= 40:
                self._times(i, name, y)
            if here:
                with w.font(bold=True, size=NAME):
                    room = self.left - 38 - text_width(name)
                if text_width(view.type_name) <= room:  # as a whole or not at all
                    w.text(self.left - 14, y, view.type_name, colors.hint, right=True)
            self._name(i, view, y, shown, here or chosen)
            if timed and here:
                w.text(self.right - 62, y, self._count(view), colors.hint, right=True)
            tip = "Hide its view" if shown else "Show its view"
            if w.eye(shown, tip, f"shown{i}", self.right - 21, y):
                (viewer.hide if shown else viewer.show)(name)
            yield Lane(name, y, 14, ground)

    def _name(self, i, view, y, shown, lit):
        """Click it to bring a view on screen, drag it to place the view."""
        w, colors = self.ui.widgets, self.ui.colors
        clicked, _ = w.target(view.name, f"view{i}", 0, y, self.left - 6, ROW)
        with w.font(bold=True, size=NAME):
            text = fit(view.name, self.left - 38)
            ink = (colors.bright if lit else colors.text) if shown else colors.hint
            w.text(14, y, text, ink)
        if text != view.name:
            w.tip(view.name)
        if imgui.is_item_activated():
            self.ui.moving.take(view, None)
        elif clicked and not dragged():
            if not view.visible:
                self.viewer.show(view.name)
            self.ui.focus(view)

    # The pointer.

    def _aim(self, name, x):
        """The event or the interval next to the pointer in a row, or else only the time."""
        t, stamps = self._time_at(x), self.stamps.get(name)
        found = stamps and stamps.ready and stamps.nearest(t, 5 * self.length / self.width)
        if not found:
            return Spot(name, t)
        position, time = found
        return Spot(name, time, position, exact=time != t)  # else t lies within an interval

    def _times(self, i, name, y):
        """Click to go to a timestamp and select it, drag to move the cursor."""
        clicked, _ = self.ui.widgets.target(
            "", f"times{i}", self.left - 4, y, self.width + 8, ROW
        )
        io = imgui.get_io()
        x = io.mouse_pos.x
        if imgui.is_item_hovered():
            if io.key_ctrl or io.key_super:  # else the wheel scrolls the rows
                self.ui.scroll(None, self.viewer._anchor_time)
            self._spot = self._aim(name, x)
            imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
        if self._drags():
            if self._grip is None:
                self.viewer._clock.remember()
                self._grip = 0.0
            t = self._time_at(x)
            if t != self.viewer.time:
                self.viewer.pause()
                self.viewer.seek(t)
        elif clicked and not dragged():
            spot, viewer = self._aim(name, x), self.viewer
            # As in a plot, a click on another input where there is nothing lets go.
            if spot.position is None and viewer.selected not in (None, viewer.views[name]):
                viewer._select()
            self._click(spot)

    def _drags(self):
        """Whether the pointer drags the last item, also in the draw that lets it go.

        A press first forgets the grip of the drag before.
        """
        if imgui.is_item_activated():
            self._grip = None
        return (imgui.is_item_active() or imgui.is_item_deactivated()) and dragged()

    def _click(self, spot):
        """Go there. The second click of two shows the whole session again."""
        if self.zoomed and imgui.get_io().mouse_clicked_last_count[0] == 2:
            self.show_all()
        else:
            self._go(spot)

    def _go(self, spot):
        viewer = self.viewer
        if self._problem(spot.name):
            del self._reads[spot.name]  # another try
        viewer.jump(spot.time)
        if spot.position is not None:
            viewer._select(viewer.views[spot.name], spot.position)
        if spot.name is not None:
            self.ui.focus(viewer.views[spot.name])

    def _strip(self):
        """The bar's part of the session. Drag the window here, or click its row."""
        viewer, x = self.viewer, imgui.get_io().mouse_pos.x
        clicked, _ = self.ui.widgets.target(
            "", "strip", self.left - 4, self.bottom - BAR / 2, self.width + 8, BAR
        )
        spot = None
        if imgui.is_item_hovered():
            name = None if self.open else self.bar
            self.ui.scroll(None, viewer._anchor_time)
            spot = self._spot = self._aim(name, x)
            imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
        if self._drags():
            if self._grip is None:
                low, high = self._window_edges()
                press = x - imgui.get_mouse_drag_delta(0, 0).x
                start, stop = viewer._window.bounds
                seen = start < self.start + self.length and stop > self.start
                held = seen and low - 3 <= press <= high + 3
                self._grip = self._x(viewer.center) - press if held else 0.0
                viewer._clock.remember()
            # Beyond the ends too, or the window could not get there with its edge held.
            t = self.start + (x + self._grip - self.left) / self.width * self.length
            if t != viewer.center:
                viewer._carry(t)
        elif clicked and spot is not None and not dragged():
            self._click(spot)

    def _window_edges(self):
        """The left and the right edge of the window on the session, wide enough to find."""
        low, high = (self._x(t) for t in self.viewer._window.bounds)
        end = self.left + self.width
        low, high = min(max(low, self.left - 2), end), min(max(high, self.left), end + 2)
        wide = max(4, high - low)
        low = min(max((low + high - wide) / 2, self.left - 2), end - wide + 2)
        return round(low), round(low + wide)

    # Drawing.

    def _session(self, lanes):
        viewer, colors, draw = self.viewer, self.ui.colors, imgui.get_window_draw_list()
        low, high = self._window_edges()
        end = self.bottom - BAR if self.open else self.bottom
        top, bottom = self.top + 2, end - 2
        above = self.top + 6 if self.open else top  # where rows that scroll are cut
        if self.open:
            self._axis(end)
        if self.zoomed:
            self._part(draw)
        sides = self.left - 4, self.left + self.width + 4
        draw.push_clip_rect((sides[0], above), (sides[1], bottom))
        for lane in lanes:
            self._lane(draw, lane, 0)
        draw.pop_clip_rect()
        if not lanes:
            y = self.bottom - BAR / 2
            draw.add_rect_filled(
                (self.left, y), (self.left + self.width, y + 1), u32(colors.rail)
            )
        # What lies in the window once more, lighter. ImGui would mix light and wash it out.
        ground = u32(mix(colors.surface, colors.bright, LIGHT))
        draw.add_rect_filled((low, top), (high, bottom), ground)
        draw.push_clip_rect((low, above), (high, bottom))
        for lane in lanes:
            self._lane(draw, lane, 1, low, high)
        draw.pop_clip_rect()
        edge = u32(mix(colors.surface, colors.bright, 0.75))
        draw.add_rect((low, top), (high, bottom), edge, 2)
        draw.push_clip_rect((sides[0], top), (sides[1], bottom))
        if viewer.loop is not None:
            start, stop = map(self._x, viewer.loop)
            corners = (start, bottom - 2), (max(stop, start + 2), bottom)
            draw.add_rect_filled(*corners, u32(colors.bright))
        now = math.floor(self._x(viewer.time))
        draw.add_rect_filled((now, top), (now + 2, bottom), u32(colors.bright))
        draw.pop_clip_rect()
        if self._spot is not None:
            self._flag(end)

    def _part(self, draw):
        """A line for the whole session at the upper edge, brighter where the part on show is."""
        colors, y = self.ui.colors, self.top
        wide = max(8, self.length / self.whole * self.width)
        share = (self.start - self.viewer.start) / (self.whole - self.length)
        x = self.left + share * (self.width - wide)
        end = self.left + self.width
        draw.add_rect_filled((self.left, y), (end, y + 2), u32(colors.rail))
        draw.add_rect_filled((x, y), (x + wide, y + 2), u32(colors.text))

    def _lane(self, draw, lane, light, low=-math.inf, high=math.inf):
        """The marks of one row, or only those between two places in the `light` of the window."""
        name, y, height, ground = lane
        colors, ends = self.ui.colors, (self.left, self.left + self.width)
        if light and ground is not None:
            ground = mix(ground, colors.bright, LIGHT)
            draw.add_rect_filled((low, y - ROW / 2), (high, y + ROW / 2), u32(ground))
        words = self._instead(name)
        if words is not None and self.open:
            text, ink = words
            ink = u32(mix(ink, colors.bright, light * LIGHT))
            draw.add_text(
                (ends[0], math.ceil(y - FONT_SIZE / 2 - 0.5)), ink, fit(text, self.width)
            )
            return
        if not self.open:
            rail = mix(colors.rail, colors.bright, light * LIGHT)
            middle = math.floor(y)
            draw.add_rect_filled((ends[0], middle), (ends[1], middle + 1), u32(rail))
        for x0, x1, half, *inks in self._drawn(name, height):
            if x1 > low and x0 < high:
                draw.add_rect_filled((x0, y - half), (x1, y + half), inks[light])
        self._chosen(draw, lane)

    def _instead(self, name):
        """What to say about a row without marks, and its ink."""
        colors = self.ui.colors
        if name not in self.stamps:
            return "", colors.hint  # a probe has no times
        if self.stamps[name].ready:
            return None
        if problem := self._problem(name):
            return f"Could not read its times. {problem}. Click to try again", colors.error
        return "Reading its times…", colors.hint

    def _chosen(self, draw, lane):
        """The event or interval that is selected or under the pointer, in bright."""
        viewer, spot, stamps = self.viewer, self._spot, self.stamps[lane.name]
        view, ink = viewer.views[lane.name], u32(self.ui.colors.bright)
        if stamps.kind == "samples" or (stamps.kind == "events" and view.has_rows):
            return
        chosen = {view.picked, spot.position if spot and spot.name == lane.name else None}
        for i in chosen - {None}:
            half = lane.height / 2 + 1
            if stamps.kind == "events":
                x = math.floor(self._x(stamps.times()[i]))
                low, high = (x - 0.5, lane.y - half), (x + 2, lane.y + half)
                draw.add_rect_filled(low, high, ink)
            elif view.track.interval_visible(i):
                x0, x1 = (round(self._x(t)) for t in view.track.support[i])
                low, high = (x0 - 1, lane.y - half), (max(x0 + 2, x1 + 1), lane.y + half)
                draw.add_rect(low, high, ink, 1.5, thickness=1.5)

    def _drawn(self, name, height):
        """Rectangles around the middle of a row: left, right, half the height and two inks.

        They stay the same until the input, its colors, the size of the window or the part
        on show change.
        """
        view, stamps, colors = self.viewer.views[name], self.stamps[name], self.ui.colors
        if not stamps.ready:
            return ()
        paint = None if stamps.kind == "samples" else view.primary.paint
        row = view.told if stamps.kind == "events" and view.has_rows else None
        groups = view.track.groups if stamps.kind == "intervals" else None
        shown = view.track.visible if stamps.kind == "intervals" else None
        # The objects themselves, so that no other one gets the identity of an old one.
        needs = paint, groups, shown, colors
        sizes = height, row, self.left, self.width, self.start, self.length
        last = self._marks.get(name)
        if last and last[1] == sizes and all(a is b for a, b in zip(last[0], needs)):
            return last[2]
        marks = list(self._make(view, stamps, height, row))
        self._marks[name] = needs, sizes, marks
        return marks

    def _inks(self, color, share):
        """A color at this strength over the surface, and the same in the light of the window."""
        ink = mix(self.ui.colors.surface, color, share)
        return u32(ink), u32(mix(ink, self.ui.colors.bright, LIGHT))

    def _make(self, view, stamps, height, row):
        colors, left, width = self.ui.colors, self.left, self.width
        if stamps.kind == "samples":
            inks = self._inks(colors.stack, 0.5)
            rates = stamps.rates(width)
            few = stamps.few(self._columns, room=2)
            # A thin line for the epochs and a mark for each sample while there is room. Where
            # they crowd, height is the sampling rate.
            halves = np.where(rates > 0, 0.5 if few else np.rint(height * _tall(rates)) / 2, 0)
            for x0, x1, half in _steps(halves):
                yield left + x0, left + max(x1, x0 + 1.5), half, *inks
            for t in stamps.times_in_view() if few else ():
                x = math.floor(self._x(t))
                yield x, x + 1, min(height, 10) / 2, *inks
        elif stamps.kind == "intervals":
            bounds, positions = stamps.interval_blocks(width)
            table, inks = view.primary.paint.table, {}
            for (start, end), i in zip(bounds, positions):
                color = table[i]
                key = color.tobytes()
                if key not in inks:
                    inks[key] = self._inks(color, 0.62)
                x0 = round(self._x(start))
                yield x0, max(x0 + 1, round(self._x(end))), height / 2, *inks[key]
        else:
            color = view.chosen.color if view.has_rows else view.primary.color
            color = color or view.probe_color or colors.stack
            inks = self._inks(color, 0.72 if row is None else 0.24)
            yield from self._crowd(stamps, None, height, inks)
            if row is not None:
                inks = self._inks(view.primary.paint.table[row], 1.0)
                yield from self._crowd(stamps, row, height, inks)

    @property
    def _columns(self):
        """How many parts of the session have a count of their own, two pixels wide."""
        return max(20, self.width // 2)

    def _crowd(self, stamps, row, height, inks):
        """Single marks while there is room for them. Where they crowd, height is how many."""
        count = self._columns
        if stamps.few(count, row):
            for t in stamps.times_in_view(row):
                x = math.floor(self._x(t))
                yield x, x + 2, height / 2, *inks
            return
        counts, top = stamps.columns(count, row)
        # In half pixels, so that columns of about the same height are one rectangle.
        halves = np.where(counts, np.maximum(1, np.rint(counts / top * height) / 2), 0)
        size = self.width / count
        for first, stop, half in _steps(halves):
            yield self.left + first * size, self.left + stop * size, half, *inks

    def _words(self, spot):
        """What the pointer is on, in a few words, or None if there is nothing to say."""
        name, t, i, _ = spot
        stamps, view = self.stamps[name], self.viewer.views[name]
        if not stamps.ready:
            return None
        if i is not None and stamps.kind == "events":
            return f"{grouped(i)}  {t:.3f} s"
        if i is not None:
            start, end = view.track.support[i]
            groups = view.track.groups
            label = f"{groups.names[groups.codes[i]]}  " if groups else ""
            return f"{view.row_name(i)}  {label}{lasting(end - start)}"
        near = stamps.spans[:, 1].searchsorted(t)
        inside = near < len(stamps.spans) and stamps.spans[near, 0] <= t
        # Without a position there is no event or interval here. A group tells its rate.
        if not inside or (stamps.kind != "samples" and not view.has_rows):
            return "none here"
        if stamps.kind == "events":
            row, count = view.told, self._columns
            counts, _ = stamps.columns(count, row)
            # The first pixel of a column must not be rounded to the one before.
            here = min(count - 1, int((t - self.start) / self.length * count + 1e-4))
            unit = "" if row is None else f"unit {view.row_name(row)}  "
            rate = counts[here] * count / self.length
            # In whole numbers a slow unit would have a rate of 0 at its spikes.
            rate = grouped(round(rate)) if rate >= 1 else f"{rate:.1g}"
            return f"{unit}{rate} spikes/s"
        if view in self.viewer.cameras.values():
            return f"frame {grouped(view.video.index_at(t))}"
        rate = stamps.rates(self.width)[min(self.width - 1, int(self._x(t) - self.left + 1e-4))]
        # A sample that is alone in its epoch has none.
        return f"{grouped(float(f'{rate:.3g}'))} Hz" if rate * self.whole > 1.01 else None

    def _written(self, spot):
        digits = decimals(self.length / 2000) + 2 * spot.exact
        return f"{spot.time:.{min(6, digits)}f}"

    def _told(self, spot):
        """The width of the time on the card, the words after it and the width of both.

        The open rows light up the name of the input, so there the words leave it out.
        """
        size = self.ui.widgets.width(self._written(spot), bold=True) + 14
        words = spot.name and self._words(spot)
        about = "  ".join(filter(None, (None if self.open else spot.name, words)))
        about = fit(about, self.width - size - 10)
        return size, about, size + (text_width(about) + 10 if about else 0)

    def _place(self, spot, wide):
        """The left edge of a card on the axis, around the pointer as far as there is room."""
        x = math.floor(self._x(spot.time)) - wide / 2
        return max(self.left - 4, min(x, self.left + self.width - wide + 4))

    def _flag(self, end):
        """The time under the pointer, on the axis or above the bar with what is there."""
        w, colors, spot = self.ui.widgets, self.ui.colors, self._spot
        time, x = self._written(spot), math.floor(self._x(spot.time))
        draw = imgui.get_window_draw_list()
        line = u32(mix(colors.surface, colors.bright, 0.5))
        size, about, wide = self._told(spot)
        if self.open:
            draw.add_rect_filled((x, self.top + 1), (x + 1, end + 5), line)
            place = self._place(spot, wide)
            w.card(place, end + 5, wide, 18, 3)
            w.text(place + 7, end + 14, time, colors.bright, bold=True)
            w.text(place + size + 3, end + 14, about, colors.text)
            return
        draw.add_rect_filled((x, self.top + 1), (x + 1, self.bottom - 3), line)
        place, y = max(4, min(x - wide / 2, self.right - wide - 4)), self.top - 20
        place = self.ui.rulers.beside(place, y, wide)
        front = imgui.get_foreground_draw_list()  # over the rulers, which are windows
        w.card(place, y, wide, 18, 3, front)
        with w.font(bold=True):
            front.add_text((round(place + 7), y + 2), u32(colors.bright), typeset(time))
        if about:
            front.add_text((round(place + size + 3), y + 2), u32(colors.hint), about)

    def _axis(self, y):
        """Session time below the rows."""
        w, colors = self.ui.widgets, self.ui.colors
        step = tick_step(self.length, self.width, 90)
        digits = max(0, -math.floor(math.log10(step) + 1e-9))
        first = math.ceil(self.start / step - 1e-9)
        last = math.floor((self.start + self.length) / step + 1e-9)
        low = high = -math.inf  # the ends of the card, which hides no half of a label
        if self._spot is not None:
            wide = self._told(self._spot)[2]
            low = self._place(self._spot, wide)
            high = low + wide
        for k in range(first, last + 1):
            x = self._x(k * step)
            text = f"{k * step:.{digits}f}" if digits else grouped(round(k * step))
            text += " s" * (k == last)
            w.rect(math.floor(x), y + 1, 1, 5, colors.muted, 0)
            half = text_width(text) / 2
            x = min(x, self.left + self.width + 6 - half)  # clear of the speed
            if x + half + 5 < low or x - half - 5 > high:
                w.text(x - half, y + 15, text, colors.hint)

    def _length(self, x, y):
        """How much time the window shows. It changes around the cursor, like with the keys."""
        viewer = self.viewer
        changed, span = self.ui.widgets.knob(
            "",
            "span",
            visible_time(viewer.span),
            viewer.span,
            lambda held, pixels: held * math.exp(pixels / 60),
            x,
            y,
            60,
            own=False,
            unit="s",
            about=f"Length of the window ({self.ui.shortcuts['zoom'].label})",
        )
        if changed and span is None:
            span = viewer._clock.opening
        if changed and span > 0:
            viewer._zoom(span / viewer.span)

    def _speed(self, x, y):
        viewer = self.viewer

        def move(held, pixels):
            new = bounded(held * math.exp(pixels / 60), held, SPEEDS[0] / 10, SPEEDS[-1] * 10)
            return 1.0 if abs(new - 1) < 0.06 else float(f"{new:.2g}")

        changed, speed = self.ui.widgets.knob(
            "",
            "speed",
            f"{viewer.speed:.3g}×",
            viewer.speed,
            move,
            x,
            y,
            44,
            own=viewer.speed != 1,
            about=f"Playback speed ({self.ui.shortcuts['rate'].label})",
        )
        if changed and speed is None:
            viewer.speed = 1.0
        elif changed and speed > 0:
            viewer.speed = speed

    def _bar(self, y):
        viewer, ui, w, colors = self.viewer, self.ui, self.ui.widgets, self.ui.colors
        keys, run = ui.shortcuts, ui.run
        sign = icons.ICON_FA_PAUSE if viewer.playing else icons.ICON_FA_PLAY
        if w.icon(sign, keys["toggle"].tip, "play", 21, y, ink=colors.text, width=30):
            run("toggle")
        looping = viewer.loop is not None
        label = fit(ui.steps.label, self.left - 92 - 24 * looping)
        size = text_width(label)
        small = {"ink": colors.text, "size": 9, "width": 20}
        if w.icon(icons.ICON_FA_CHEVRON_LEFT, "Previous (←)", "previous", 50, y, **small):
            run("step", -1)
        ink = colors.text
        if ui.steps.stops:
            clicked, hot = w.target("", "stepped", 62, y, size)
            imgui.set_item_tooltip("Next view (Tab)")
            if clicked:
                run("cycle", 1)
            ink = colors.bright if hot else ink
        w.text(62, y, label, ink)
        if w.icon(icons.ICON_FA_CHEVRON_RIGHT, "Next (→)", "next", 74 + size, y, **small):
            run("step", 1)
        if looping:
            sign, tip = icons.ICON_FA_REPEAT, f"Stop looping ({keys['loop'].label})"
            if w.icon(sign, tip, "looping", 100 + size, y, ink=colors.bright, width=24):
                run("loop")
        right = self.right - 6
        if self._lengthy:
            self._length(right - 162, y)
        self._speed(right - 102, y)
        chevron = icons.ICON_FA_CHEVRON_DOWN if self.open else icons.ICON_FA_CHEVRON_UP
        tip = f"{'Fold' if self.open else 'Show'} the session ({keys['session'].label})"
        if w.icon(chevron, tip, "session", right - 44, y, ink=colors.text, size=10, width=28):
            self.toggle()
        lens = icons.ICON_FA_MAGNIFYING_GLASS
        if w.icon(
            lens,
            f"Find ({keys['find'].label})",
            "find",
            right - 15,
            y,
            ink=colors.text,
            width=28,
        ):
            run("find")
