"""A probe as a view: its contacts in depth, shanks side by side, in the colors of their rows."""

from collections import namedtuple
from copy import copy

import numpy as np
from imgui_bundle import imgui

from .coloring import ROWS, Paint, check_paint
from .fields import Field
from .legends import TOOLS_WIDTH
from .theme import pack, rgba, u32, veil
from .views import Hover, View
from .widgets import FONT_SIZE, fit, text_width

DEPTH = "y_um"  # what the colors follow without rows to take them from
LARGEST = 12  # pixels of a contact where there is room
SHARES = 0.2, 0.5, 0.95  # opacity of a contact left out, of one stepped over and of a shown one

# Middle and size of the contacts in pixels, the middle and the half width of the shanks, and
# the lowest and highest pixel row with a contact.
Places = namedtuple("Places", "x y wide high shanks half top bottom")


class ProbeView(View):
    """The contacts of one probe. They have no time, but the rows of other views follow them."""

    look = "contacts"
    noun = "contact"
    has_rows = True
    tabled = False  # they are all in the picture
    sizes = ()

    def __init__(self, subplot, link, panels, colors):
        self.link = link
        self.panels = panels  # those with rows on this probe, in the order of the inputs
        self.trial = None  # which contacts a box that is still being drawn would keep
        self._last = None  # the places of the last draw and the rectangle that they are for
        self._measure()
        probe, (x, y) = link.probe, link.xy.T
        shank = Field("shank", probe.shank_ids, labels=tuple(link.shanks))
        geometry = shank, Field("x_um", x, "µm"), Field(DEPTH, y, "µm")
        self.color_fields = {field.name: field for field in geometry}
        units = {p.name: Field(p.name, self._units(p)) for p in panels if p.track.is_group}
        self.fields = units | self.color_fields
        self.live_fields = ()
        super().__init__(subplot, probe.name, "Probe", colors)
        subplot.controller.enabled = False

    def _units(self, panel):
        """The units of a group at each contact, in words."""
        names = [[] for _ in range(self.count)]
        for i, site in enumerate(self.link.contacts[panel.name]):
            names[site].append(panel.row_name(i))
        return [", ".join(some) or "none" for some in names]

    def _measure(self):
        """The columns of contacts on a shank, and the least step in depth within a column."""
        x, y = self.link.xy.T
        self._across, wide, cell = np.zeros(len(x)), 0.0, np.inf
        for sites in self.link.shanks.values():
            self._across[sites] = x[sites] - (x[sites].min() + x[sites].max()) / 2
            wide = max(wide, np.ptp(x[sites]))
            order = sites[np.lexsort((x[sites], y[sites]))]
            beside = np.diff(x[order])[np.diff(y[order]) == 0]
            cell = min(cell, beside.min(initial=np.inf))
        # Without two contacts at one depth, the outer ones lie in two columns.
        cell = cell if np.isfinite(cell) else wide or 1.0
        self._across /= cell
        self._columns = wide / cell + 1
        self._step = np.ptp(y) or 1.0
        for sites in self.link.shanks.values():
            order = sites[np.argsort(y[sites], kind="stable")]
            for k in range(1, len(order)):
                steps = y[order[k:]] - y[order[:-k]]
                if steps.min() >= self._step:
                    break
                apart = abs(self._across[order[k:]] - self._across[order[:-k]])
                over = (steps > 0) & (apart < 1)
                self._step = min(self._step, steps[over].min(initial=np.inf))

    # What the inspector, the keys and the name line ask of every view.

    @property
    def count(self):
        return len(self.link.xy)

    def row_name(self, i):
        return str(self.link.probe.contact_ids[i])

    def shows(self, i):
        return bool(self.link.lit[i])

    @property
    def told(self):
        """Also a contact without rows on show, which has its place here all the same."""
        return self.picked

    @property
    def shown_count(self):
        return int(self.link.lit.sum())

    @property
    def order(self):
        """The shown contacts, shank by shank from the top."""
        x, y = self.link.xy.T
        shank = self.color_fields["shank"].codes
        order = np.lexsort((x, -y, shank))
        return order[self.link.lit[order]]

    def _usual_fields(self):
        return [*self.color_fields, *(k for k in self.fields if k not in self.color_fields)]

    def readers(self):
        return {}

    # Colors.

    @property
    def host(self):
        """The first view that follows and has colored rows, unlike an image or a path."""
        following = (p for p in self.panels if p.name in self.link.targets)
        return next((p for p in following if not (p.heatmap or p.state)), None)

    def follows(self, look, rule=None):
        by = (rule or self.rule(look)).by
        if by in (None, ROWS):
            return ROWS if self.host else DEPTH
        return by

    @property
    def paint(self):
        return self.contact_paint(self.rule(self.look))

    def contact_paint(self, rule):
        """The color of each contact. One without a row to take it from is grey."""
        by, colors = self.follows(self.look, rule), self.colors
        if by != ROWS:
            field = self.color_fields.get(by)
            return Paint(rule, by, self.count, colors.stack, colors, field)
        paint = copy(self.host.primary.paint)
        table = np.repeat(rgba([colors.contact]), self.count, axis=0)
        # The first of several units on a contact gives it its color.
        table[self.link.contacts[self.host.name][::-1]] = paint.table[::-1]
        own = {i: color for (owner, i), color in rule.own.items() if owner is None}
        for i, color in own.items():
            table[i] = rgba([color])
        paint.by, paint.count, paint.table = ROWS, self.count, table
        paint.color = None if own else paint.color
        return paint

    def color_key(self, key, by, chosen):
        if chosen and by in self.color_fields:
            return by, self.color_fields[by].code_for(key)
        return None, int(self.link.indices([key])[0])

    def check_colors(self, look, rule, limits):
        if self.follows(look, rule) == ROWS and (ROWS in rule.maps or limits is not None):
            raise ValueError(
                f"The contacts of {self.name} have the colors of their rows. Pass by={DEPTH!r} "
                "or another field as well"
            )
        check_paint(self.contact_paint(rule), rule, limits)

    def repaint(self):
        """The next draw asks for the colors again, because they can come from other views."""

    # Places on the canvas.

    @property
    def places(self):
        rect = self.subplot.viewport.rect
        if self._last is None or self._last[0] != rect:
            self._last = rect, self._place(*rect)
        return self._last[1]

    def _place(self, left, top, width, height):
        """Shanks share the width. A contact is a square, or wider where rows are dense."""
        y, count = self.link.xy[:, 1], len(self.link.shanks)
        slot = (width - 12) / count
        # A name line that has no room for the longest contact goes on below the name.
        longest = max((f"{self.row_name(i)}{y[i]:g} µm" for i in range(self.count)), key=len)
        beside = text_width(self.name + longest) + 32 <= width - TOOLS_WIDTH
        first = top + (44 if beside else 60)
        last = top + height - (50 if count > 1 else 36)
        last = max(first + 1, last)
        scale = (last - first) / (np.ptp(y) or 1.0)
        step, room = self._step * scale, 0.52 * slot / self._columns
        high = max(1.0, min(LARGEST, room, step - min(1.6, 0.35 * step)))
        wide = max(1.0, min(LARGEST, room, max(high, 4.0)))
        gap = min(3.0, 0.3 * slot / self._columns)
        shanks = left + 6 + slot * (np.arange(count) + 0.5)
        x = shanks[self.color_fields["shank"].codes] + self._across * (wide + gap)
        half = (self._columns * (wide + gap) - gap) / 2 + 5.5
        ys = last - (y - y.min()) * scale
        return Places(x, ys, wide, high, shanks, half, first, last)

    def hover_at(self, x, y):
        """The contact at a place on the canvas, or the nearest one beside its edge."""
        at = self.places
        dx, dy = abs(at.x - x), abs(at.y - y)
        near = np.flatnonzero((dx <= at.wide / 2 + 3) & (dy <= at.high / 2 + 3))
        if not len(near):
            return Hover(None, None)
        return Hover(None, None, item=int(near[np.hypot(dx[near], dy[near]).argmin()]))

    def shank_at(self, x, y):
        """The ID of the shank whose number is at a place on the canvas, or None."""
        at, (_, top, _, height) = self.places, self.subplot.viewport.rect
        away = abs(at.shanks - x)
        k = int(away.argmin())
        if len(away) < 2 or not top + height - 20 <= y < top + height or away[k] > at.half:
            return None
        return tuple(self.link.shanks)[k]

    def inside(self, start, end):
        """Which contacts a box between two places on the canvas touches."""
        at = self.places
        (left, right), (top, bottom) = map(sorted, zip(start, end))
        inside = (at.x + at.wide / 2 >= left) & (at.x - at.wide / 2 <= right)
        return inside & (at.y + at.high / 2 >= top) & (at.y - at.high / 2 <= bottom)

    # The picture.

    def overlay(self, hover, waiting, problem):
        draw, colors, at = imgui.get_background_draw_list(), self.colors, self.places
        left, top, width, height = self.subplot.viewport.rect
        draw.push_clip_rect((left, top), (left + width, top + height))
        for middle in at.shanks.tolist():
            low, high = middle - at.half, middle + at.half
            tip = (high, at.bottom + 10), (middle, at.bottom + 26), (low, at.bottom + 10)
            outline = [(low, at.top - 12), (high, at.top - 12), *tip]
            draw.add_convex_poly_filled(outline, u32(colors.raised))
            draw.add_polyline(outline, u32(colors.rail), 1.0, imgui.ImDrawFlags_.closed)
        link = self.link
        shown = link.lit.astype(int) + link.selected if self.trial is None else 2 * self.trial
        share = np.array(SHARES, np.float32)[shown][:, None]
        inks = share * self.paint.table + (1 - share) * rgba([colors.raised])
        half = np.array([at.wide, at.high]) / 2
        middles = np.column_stack((at.x, at.y))
        rounding = 2 if at.high > 6 else 0
        for low, high, ink in zip(
            (middles - half).tolist(), (middles + half).tolist(), pack(inks)
        ):
            draw.add_rect_filled(low, high, ink, rounding)
        if len(at.shanks) > 1:
            pointed = None if hover is None else self.shank_at(*imgui.get_io().mouse_pos)
            slot = (width - 12) / len(at.shanks)
            for key, middle in zip(link.shanks, at.shanks.tolist()):
                text = fit(str(key), slot - 4)
                place = middle - text_width(text) / 2, top + height - 10 - FONT_SIZE / 2
                draw.add_text(
                    place, u32(colors.bright if key == pointed else colors.hint), text
                )
            if pointed is not None:
                alone = np.array_equal(np.flatnonzero(link.selected), link.shanks[pointed])
                imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
                imgui.set_tooltip("Show all shanks" if alone else f"Keep shank {pointed}")
        draw.pop_clip_rect()
        if self.picked is not None:
            self.ring(self.picked, filled=True)

    def ring(self, i, *, filled=False):
        """Bring one contact out, the selected one also with its color."""
        draw = imgui.get_background_draw_list()
        at, ink, (left, top, *size) = self.places, u32(self.colors.bright), self._last[0]
        x, y, dx, dy = float(at.x[i]), float(at.y[i]), at.wide / 2, at.high / 2
        draw.push_clip_rect((left, top), (left + size[0], top + size[1]))
        if filled:
            draw.add_rect_filled((x - dx, y - dy), (x + dx, y + dy), ink, 2)
        low, high = (x - dx - 2.5, y - dy - 2.5), (x + dx + 2.5, y + dy + 2.5)
        draw.add_rect(low, high, ink, 3, thickness=1.5)
        draw.pop_clip_rect()

    def box(self, start, end):
        """The box of a drag that is still going on."""
        draw = imgui.get_background_draw_list()
        left, top, width, height = self.subplot.viewport.rect
        (x0, x1), (y0, y1) = map(sorted, zip(start, end))
        draw.push_clip_rect((left, top), (left + width, top + height))
        draw.add_rect_filled((x0, y0), (x1, y1), veil(self.colors, 0.09))
        draw.add_rect((x0, y0), (x1, y1), u32(self.colors.bright, 0.9))
        draw.pop_clip_rect()
