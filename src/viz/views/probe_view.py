"""A probe as a view: its contacts in depth, shanks side by side, with the rows of one input."""

import math
from collections import namedtuple
from copy import copy

import numpy as np
from imgui_bundle import imgui

from ..data.fields import Field
from ..data.filters import Filters
from ..style.coloring import ROWS, Paint, check_paint
from ..style.scales import tick_step
from ..style.theme import pack, rgba, u32, veil
from ..style.widgets import FONT_SIZE, TOOLS_WIDTH, fit, text_width
from .base import Hover, View

DEPTH = "y_um"  # what the colors follow without rows to take them from
LARGEST = 12  # pixels of a contact where there is room
# Opacity of a contact that is left out, of one without a row in the input, and of one with it.
SHARES = 0.2, 0.5, 0.95
NONE = "none"  # of the rows on a contact that an input has nothing for
COLUMN = 3  # µm across within which contacts at different depths lie in one column
# Pixels that a shank goes on above its highest contact, below its lowest one, and to its tip.
TOP, SHOULDER, TIP = 12, 10, 26
# Pixels for the depth scale, beside a probe that stands and below one that lies.
SIDE, BELOW = 42, 24

# On the canvas: the middles of the contacts, their size, the middle and half the width of each
# shank, also of those without contacts, how far their numbers go on from the tip, where the
# highest and the lowest contact are, the pixels per µm, whether the probe lies on its side, and
# whether there is room for a second line below the name, and the pixels between two shanks.
Places = namedtuple(
    "Places", "x y wide high shanks half named highest lowest scale lies two free"
)


class ProbeView(View):
    """The contacts of one probe. They have no time, but the rows of other views follow them.

    A contact is a place, and each linked input has none, one or several rows there. The probe
    shows one input at a time: its colors, and which of its rows are on show.
    """

    look = "contacts"
    orientations = "auto", "upright", "sideways"
    noun = "contact"
    has_rows = True
    sizes = ()

    def __init__(self, subplot, link, panels, colors):
        self.link = link
        self.panels = panels  # those with rows on this probe, in the order of the inputs
        self.orientation = "auto"
        self.chosen_input = None  # the name of the one to show, None leaves it to viz
        self.trial = None  # which contacts a box that is still being drawn would keep
        self.filters = Filters(self)  # which choose the contacts for all views that follow
        self._kept = None, None, None  # the kept contacts: as a mask, as positions and as a set
        self._last = None  # the places of the last draw and the rectangle that they are for
        self._measure()
        probe, (x, y) = link.probe, link.xy.T
        geometry = (
            link.shank_field(probe.shank_ids),
            Field("x_um", x, "µm"),
            Field(DEPTH, y, "µm"),
        )
        self.color_fields = {field.name: field for field in geometry}
        # The inputs that the contacts can show. Their positions keep their own names.
        self.inputs = {p.name: p for p in panels if p.name not in self.color_fields}
        rows = {name: Field(name, self._rows(p)) for name, p in self.inputs.items()}
        self.fields = rows | self.color_fields
        self.live_fields = ()
        super().__init__(subplot, probe.name, "Probe", colors)
        subplot.controller.enabled = False

    def _rows(self, panel):
        """The channel or the units at each contact, in words."""
        names = [[] for _ in range(self.count)]
        for i, site in enumerate(self.link.contacts[panel.name]):
            names[site].append(panel.row_name(i))
        return [", ".join(some) or NONE for some in names]

    def _measure(self):
        """The column of each contact, and the least step in depth of rows and in a column."""
        x, y = self.link.xy.T.round(3)  # a sine or a sum leaves depths that are not quite equal
        shanks = self.link.shanks.values()
        # The least µm between two columns and between two contacts at one depth, and the most
        # contacts at one depth.
        self._across, cell, near, most = np.zeros(len(x)), np.inf, np.inf, 1
        for sites in shanks:
            order = sites[np.lexsort((x[sites], y[sites]))]
            beside = np.diff(x[order])[np.diff(y[order]) == 0].min(initial=np.inf)
            near, apart = min(near, beside), min(COLUMN, 0.75 * beside)
            starts = []  # of the columns
            for site in sites[np.argsort(x[sites], kind="stable")]:
                if not starts or x[site] - starts[-1] >= apart:
                    starts.append(x[site])
                self._across[site] = starts[-1] - starts[0]
            cell = min(cell, np.diff(starts).min(initial=np.inf))
            most = max(most, np.unique(y[sites], return_counts=True)[1].max())
        # Only contacts at one depth need places side by side, and those of a staggered row
        # between them. Others can lie as close as they are, for example along a pointed shank.
        if np.isfinite(cell):
            self._across /= min(near, max(cell, self._across.max() / (2 * most - 1)))
        self._columns = self._across.max() + 1
        self._row = np.diff(np.unique(y)).min(initial=np.inf)
        self._step = np.inf
        for sites in shanks:
            order = sites[np.argsort(y[sites], kind="stable")]
            for k in range(1, len(order)):
                steps = y[order[k:]] - y[order[:-k]]
                if steps.min() >= self._step:
                    break
                apart = abs(self._across[order[k:]] - self._across[order[:-k]])
                over = (steps > 0) & (apart < 0.85)  # a contact and no gap
                self._step = min(self._step, steps[over].min(initial=np.inf))
            # One column lies in the middle of its shank, also if others have more.
            self._across[sites] += (self._columns - 1 - self._across[sites].max()) / 2
        if not np.isfinite(self._step):
            self._step = self._row if np.isfinite(self._row) else 1.0

    def rows_at(self, i):
        """The inputs with rows on a contact and their names, first the input on show."""
        shown = self.shown
        for name in sorted(self.inputs, key=lambda name: self.inputs[name] is not shown):
            if (text := self.fields[name].text(i)) != NONE:
                yield name, text

    # What the inspector, the keys and the name line ask of every view.

    @property
    def count(self):
        return len(self.link.xy)

    def row_name(self, i):
        return str(self.link.probe.contact_ids[i])

    def field(self, name):
        """A field of the contacts themselves. The rows on them have filters of their own."""
        if name not in self.color_fields:
            raise ValueError(
                f"The contacts of {self.name} have no field {name!r}. Choose from "
                f"{', '.join(self.color_fields)}"
            )
        return self.color_fields[name]

    def _keeping(self):
        mask = self.link.selected
        if self._kept[0] is not mask:
            rows = tuple(np.flatnonzero(mask).tolist())
            self._kept = mask, rows, frozenset(rows)
        return self._kept

    @property
    def columns(self):
        """The kept contacts, or None for all of them."""
        _, rows, _ = self._keeping()
        return None if len(rows) == self.count else rows

    @property
    def column_set(self):
        return self._keeping()[2]

    def keeps(self, i):
        """A kept contact can still have no row on show, which only its strength tells."""
        return i in self.column_set

    @property
    def kept_count(self):
        return len(self.column_set)

    def shows(self, i):
        return bool(self.lit_by()[i])

    @property
    def told(self):
        """Also a contact without rows on show, which has its place here all the same."""
        return self.picked

    @property
    def shown_count(self):
        return int(self.lit_by().sum())

    @property
    def order(self):
        """The shown contacts, shank by shank from the top."""
        x, y = self.link.xy.T
        shank = self.color_fields["shank"].codes
        order = np.lexsort((x, -y, shank))
        return order[self.lit_by()[order]]

    def _usual_fields(self):
        """The depth and the rows tell more about a contact than where it is across."""
        return ["shank", DEPTH, *self.inputs, "x_um"]

    def readers(self):
        return {}

    # The input on show, and the colors.

    @property
    def shown(self):
        """The view of the input whose rows the contacts show, whatever their colors follow.

        By itself it is the first one that follows, but an image only without any other. A path
        has no rows.
        """
        if self.chosen_input is not None:
            return self.inputs[self.chosen_input]
        following = [
            p for p in self.inputs.values() if p.name in self.link.targets and not p.state
        ]
        return min(following, key=lambda p: bool(p.heatmap), default=None)

    def follows(self, look, rule=None):
        by = (rule or self.rule(look)).by
        if by in (None, ROWS):
            return ROWS if self.shown else DEPTH
        return by

    @property
    def host(self):
        """The view whose colors the contacts have, or None if they follow something else."""
        return self.shown if self.follows(self.look) == ROWS else None

    def lit_by(self, selected=None):
        """The contacts to draw bright, now or after a box that would keep `selected`.

        They are those with rows on show in the input that the probe shows. A kept contact
        without any row is bright too, or nobody could see what a box keeps.
        """
        link = self.link
        selected = link.selected if selected is None else selected
        view = self.shown
        if view is None:
            return selected
        sites, lit = link.contacts[view.name], selected.copy()
        if view.name not in link.targets:
            lit[sites] = False
            lit[sites[self._on_show(view)]] = True
            return lit
        kept = link.sample(selected) if view.name in link.frames else selected
        if not view.filters.chosen:
            return kept
        lit = kept.copy()
        lit[sites] = False
        passing = sites[view.filters.passing()]
        lit[passing] = kept[passing]
        return lit

    @property
    def _bare(self):
        """The contacts without any row in the input on show, nor a color of their own."""
        bare = np.zeros(self.count, dtype=bool)
        if self.shown is not None:
            bare[:] = True
            bare[self.link.contacts[self.shown.name]] = False
            bare[[i for owner, i in self.rule(self.look).own if owner is None]] = False
        return bare

    @staticmethod
    def _on_show(view):
        """Which rows of a view are on show, by source position."""
        on = np.ones(view.count, dtype=bool)
        if view.columns is not None:
            on[:] = False
            on[list(view.columns)] = True
        return on

    @property
    def paint(self):
        return self.contact_paint(self.rule(self.look))

    def contact_paint(self, rule):
        """The color of each contact. One where the input has no row is grey."""
        by, colors = self.follows(self.look, rule), self.colors
        host = self.shown if by == ROWS else None
        if host is None:
            field = self.color_fields.get(by)
            base = colors.probes[(self.link.number - 1) % 4]
            return Paint(rule, by, self.count, base, colors, field)
        # An image has no color for each row, but the same rows have one as traces.
        lines = host.look == "rows"
        paint = copy(host.primary.paint if lines else host.row_paint(host.probe_color, colors))
        table = np.repeat(rgba([colors.contact]), self.count, axis=0)
        # The first of several units on a contact gives it its color, those on show before others.
        rows = np.lexsort((-np.arange(host.count), self._on_show(host)))  # the last one wins
        table[self.link.contacts[host.name][rows]] = paint.table[rows]
        own = {i: color for (owner, i), color in rule.own.items() if owner is None}
        for i, color in own.items():
            table[i] = rgba([color])
        paint.by, paint.count, paint.table = by, self.count, table
        paint.color = None if own else paint.color
        return paint

    def color_key(self, key, by, chosen):
        if chosen and by in self.color_fields:
            return by, self.color_fields[by].code_for(key)
        return None, int(self.link.indices([key])[0])

    def check_colors(self, look, rule, limits):
        by = self.follows(look, rule)
        if by == ROWS and (by in rule.maps or limits is not None):
            raise ValueError(
                f"The contacts of {self.name} have the colors of their rows in "
                f"{self.shown.name}. Color that one, or pass by={DEPTH!r} or another field as well"
            )
        check_paint(self.contact_paint(rule), rule, limits)

    def repaint(self):
        """The next draw asks for the colors again, because they can come from other views."""

    # Places on the canvas.

    @property
    def places(self):
        dot = 1 / self.subplot.get_figure().canvas.get_pixel_ratio()
        needs = *self.subplot.viewport.rect, dot
        key = needs, self.orientation
        if self._last is None or self._last[0] != key:
            self._last = key, self._place(*needs)
        return self._last[1]

    def _place(self, left, top, width, height, dot):
        """The depth goes along the longer side, unless the orientation is set. A probe that
        lies has its tip on the left.

        All is worked out for one that stands, and turned at the end. Rows lie on whole pixels
        of the screen, or uneven gaps would look like data.
        """

        def snap(value):  # half a pixel always goes the same way
            return np.floor(np.asarray(value, float) / dot + 0.5 + 1e-6) * dot

        left, top = float(snap(left)), float(snap(top))
        y, probe = self.link.xy[:, 1], self.link.probe
        count, lies = len(probe.shanks), width > height
        if self.orientation != "auto":
            lies = self.orientation == "sideways"
        # A name line that has no room for the longest contact goes on below the name.
        longest = max((f"{self.row_name(i)}{y[i]:g} µm" for i in range(self.count)), key=len)
        # The line is larger than most words, and its names are bold.
        beside = 1.15 * text_width(self.name + longest) + 44 <= width - TOOLS_WIDTH
        beside &= lies or len(self.inputs) < 2  # the rows of several inputs need a line
        head = 32 if beside else 48
        named = 28
        # Along the depth, `before` and `after` stay free at the ends of `length`. Across it,
        # each shank has a `slot`, the first one from `start` on.
        if lies:
            # The numbers of the shanks lie left of the tips.
            named = 5 + max(min(text_width(str(key)), 60) for key in probe.shanks)
            before, after = 6 + TOP, 6 + TIP + (named if count > 1 else 0)
            start, slot, length = head, (height - head - BELOW) / count, width
        else:
            before, after = head + TOP, TIP + (24 if count > 1 else 10)
            start = max(SIDE, 16 + max(text_width(f"{end:.0f}") for end in (y.min(), y.max())))
            slot, length = (width - start - 6) / count, height
        room = max(1.0, length - before - after)
        deep = np.ptp(y)
        # More pixels per µm than for contacts of full size would only pull them apart.
        scale = min(max(1.0, (LARGEST + 3) / self._step), room / (deep or 1.0))
        even = np.floor(self._row * scale / dot + 1e-6) * dot / self._row if deep else scale
        scale = even if even >= 0.8 * scale else scale
        step, slot = self._step * scale, max(1.0, slot)
        widest = 0.52 * slot / self._columns  # that a contact may be
        gap = min(2 if self._columns > 2 else 3, 0.3 * slot / self._columns)  # of two columns
        apart = max(step - LARGEST, step - widest, min(1.6, 0.35 * step))
        between = 0 if step < 2 * dot else max(dot, float(snap(apart)))  # two rows
        tall = max(dot, float(snap(step)) - between)
        usual = 36 / tall if tall < 5 else tall + 2  # flat ones are wider
        usual = min((26 - (self._columns - 1) * gap) / self._columns, usual)
        wide = max(dot, float(snap(min(LARGEST, widest, max(tall, usual)))))
        block = self._columns * (wide + gap) - gap  # all columns of a shank
        half = min(math.ceil(block / 2 + 5.5), max(1.0, slot / 2 - 1))
        pitch = min(slot, 2 * half + 26)
        shanks = snap(start + pitch * (np.arange(count) + 0.5))
        lowest = float(snap(before + deep * scale))
        across = shanks[self.color_fields["shank"].codes] - block / 2
        across = snap(across + self._across * (wide + gap)) + wide / 2
        down = snap(lowest - (y - y.min()) * scale - step / 2)
        down += np.floor(between / 2 / dot + 1e-6) * dot
        # Rows that are closer than a pixel overlap, so that each can still be seen.
        tall = max(tall, math.floor(min(2.0, 1.5 * step) / dot + 1e-6) * dot)
        down += tall / 2
        if lies:
            end = left + math.ceil((lowest + after) / dot - 1e-6) * dot
            size, middles = (tall, wide), (end - down, top + across)
            shanks, highest, lowest = top + shanks, end - before, end - lowest
        else:
            size, middles = (wide, tall), (left + across, top + down)
            shanks, highest, lowest = left + shanks, top + before, top + lowest
        ends, free = (highest, lowest), pitch - 2 * half
        return Places(
            *middles, *size, shanks, half, named, *ends, scale, lies, not beside, free
        )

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
        at, shanks = self.places, self.link.probe.shanks
        across, below = (y, at.lowest - x) if at.lies else (x, y - at.lowest)
        away = abs(at.shanks - across)
        k = int(away.argmin())
        if len(away) < 2 or not TIP <= below < TIP + at.named:
            return None
        # The numbers of a probe that stands have the room up to the next one.
        reach = 0 if at.lies else np.diff(at.shanks).min() / 2 - 2
        if away[k] > max(at.half, reach):
            return None
        return shanks[k] if shanks[k] in self.link.shanks else None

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
        down = -1 if at.lies else 1  # towards the tip
        end = at.highest - down * TOP
        neck, tip = at.lowest + down * SHOULDER, at.lowest + down * TIP
        for middle in at.shanks.tolist():
            low, high = middle - at.half + 0.5, middle + at.half - 0.5
            outline = [(low, end), (high, end), (high, neck), (middle, tip), (low, neck)]
            if at.lies:  # the depth goes along x
                outline = [(x, y) for y, x in outline]
            draw.add_convex_poly_filled(outline, u32(colors.raised))
            draw.add_polyline(outline, u32(colors.rail), 1.0, imgui.ImDrawFlags_.closed)
        # Contacts that the step skips are off, just as those that are left out.
        lit = self.lit_by(self.trial).astype(int)
        lit *= np.where(self._bare, 1, 2)
        share = np.array(SHARES, np.float32)[lit][:, None]
        inks = pack(share * self.paint.table + (1 - share) * rgba([colors.raised]))
        half = np.array([at.wide, at.high]) / 2
        middles = np.column_stack((at.x, at.y))
        lows, highs = (middles - half).tolist(), (middles + half).tolist()
        small = min(at.wide, at.high)
        rounding = 2 if small > 6 else 1 if small >= 4 else 0
        # Where they are so dense that they overlap, the lit ones stay in view.
        for i in np.argsort(lit, kind="stable").tolist():
            draw.add_rect_filled(lows[i], highs[i], inks[i], rounding)
        for low, high, color in self.bars():
            draw.add_rect_filled(low, high, color)
        self._scale(draw, at)
        if len(at.shanks) > 1:
            self._numbers(draw, at, hover)
        draw.pop_clip_rect()
        if self.picked is not None:
            self.ring(self.picked, filled=True)

    def bars(self):
        """How many units lie at each depth of a shank: a piece for each, in its color.

        They are the units on show of the group that the contacts show. The bars begin at the
        side of the shank that has no depth scale, and all have one scale of their own.
        """
        view, at = self.shown, self.places
        room = min(20, at.free - 5)
        if view is None or not view.track.is_group or room < 3:
            return []
        rows = np.flatnonzero(self._on_show(view))
        if not len(rows):
            return []
        sites, table = self.link.contacts[view.name][rows], view.primary.paint.table[rows]
        depth, thick = (at.x, at.wide) if at.lies else (at.y, at.high)
        depth, pitch = depth[sites], self._row * at.scale
        if pitch < 3:  # rows that are too close for a bar of their own share one
            depth, thick = (np.floor(depth / 3) + 0.5) * 3, 2
        else:
            thick = min(thick, max(2, pitch - 1))
        shank = self.color_fields["shank"].codes[sites]
        # Units of one color lie together in a bar.
        order = np.lexsort((*table.T, depth, shank))
        shank, depth, inks = shank[order], depth[order], pack(table[order])
        new = np.r_[True, (np.diff(shank) != 0) | (np.diff(depth) > 0.01)]
        starts = np.flatnonzero(new)
        place = np.arange(len(order)) - starts[np.cumsum(new) - 1]
        piece = min(5, room / (place.max() + 1))
        gap = 1 if piece >= 3 else 0  # so that few can be counted
        pieces = []
        for k, y, i, ink in zip(shank.tolist(), depth.tolist(), place.tolist(), inks):
            away = at.half + 3 + i * piece
            y0, y1 = y - thick / 2, y + thick / 2
            if at.lies:
                x = float(at.shanks[k]) - away
                pieces.append(((y0, x - piece + gap), (y1, x), ink))
            else:
                x = float(at.shanks[k]) + away
                pieces.append(((x, y0), (x + piece - gap, y1), ink))
        return pieces

    def _scale(self, draw, at):
        """The depth in µm, beside the first shank or below the last one."""
        y, colors = self.link.xy[:, 1], self.colors
        low, high = y.min(), y.max()
        step = tick_step(1.0, at.scale, 64)
        edge = at.shanks[-1] + at.half if at.lies else at.shanks[0] - at.half
        marks = [i * step for i in range(math.ceil(low / step), math.floor(high / step) + 1)]
        for i, depth in enumerate(marks or [low]):  # a small probe may lie between two marks
            text = f"{depth:g}" if marks else str(round(depth))
            away = (depth - low) * at.scale
            if at.lies:
                x = math.floor(at.lowest + away) + 0.5
                draw.add_line((x, edge + 4), (x, edge + 9), u32(colors.rail))
                place = x - text_width(text) / 2, edge + 9
                text += "" if i else " µm"
            else:
                y = math.floor(at.lowest - away) + 0.5
                draw.add_line((edge - 9, y), (edge - 4, y), u32(colors.rail))
                place = edge - 13 - text_width(text), y - FONT_SIZE / 2 - 1
                if not i:
                    below = edge - 13 - text_width("µm"), place[1] + FONT_SIZE
                    draw.add_text(below, u32(colors.hint), "µm")
            draw.add_text(place, u32(colors.hint), text)

    def _numbers(self, draw, at, hover):
        """The ID of each shank at its tip. A click on one keeps that shank."""
        link, colors = self.link, self.colors
        pointed = None if hover is None else self.shank_at(*imgui.get_io().mouse_pos)
        pitch = float(np.diff(at.shanks).min())
        for key, middle in zip(link.probe.shanks, at.shanks.tolist()):
            text = fit(str(key), 60 if at.lies else pitch - 4)
            if at.lies:
                place = at.lowest - TIP - 5 - text_width(text), middle - FONT_SIZE / 2 - 1
            else:
                place = middle - text_width(text) / 2, at.lowest + 40 - FONT_SIZE / 2
            draw.add_text(place, u32(colors.bright if key == pointed else colors.hint), text)
        if pointed is not None:
            alone = np.array_equal(np.flatnonzero(link.selected), link.shanks[pointed])
            imgui.set_mouse_cursor(imgui.MouseCursor_.hand)
            imgui.set_tooltip("Show all shanks" if alone else f"Keep shank {pointed}")

    def ring(self, i, *, filled=False):
        """Bring one contact out, the selected one also with its color."""
        draw = imgui.get_background_draw_list()
        at, ink = self.places, u32(self.colors.bright)
        left, top, *size = self.subplot.viewport.rect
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
