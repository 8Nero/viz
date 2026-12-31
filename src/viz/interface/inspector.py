"""The inspector at the right edge: what a view is, how it looks and what its rows hold."""

import math
from functools import partial

import numpy as np
from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

# isort: split
# imgui-bundle must select GLFW before fastplotlib on macOS.
from fastplotlib.ui import ImguiWindow

from ..style.coloring import ONE, VALUE, full_turn
from ..style.colormaps import color_name
from ..style.scales import between, bounded, counted, grouped, number, visible_time, within
from ..style.theme import u32
from ..style.widgets import HEIGHT, NAME, fit, text_width
from ..views.layers import SHAPES, HeatmapLayer
from ..views.probe_view import ORIENTATIONS
from .facts import Facts
from .pickers import Item, search, used_colors

TITLE = 17.6  # font size of the name on top
WIDTH = 288  # until the user drags the border
GUIDE = "Keep names and values on screen"
NARROW, WIDE = 256, 620
LABEL = 78  # room for the word in front of a control
SIZES = 0.25, 4.0  # how far a drag changes the size of a mark
LINE = 31  # from one control to the next
BARS = 56  # of the histogram of an image
LENGTH_BARS = 28  # and of the one of interval lengths
LISTED = 8  # labels that show without opening a list
STATISTICS = "mean", "rms"
STEPS = 1, 2, 4, 8, 16  # rows of contacts from one shown channel to the next


def _clip(value, low, high):
    return min(high, max(low, value))


def _rate(times):
    """Samples per second, or None for times without a regular step."""
    steps = np.diff(times[:1000])
    if len(steps):
        step = np.median(steps)
        away = abs(steps - step)
        if step > 0 and np.mean(away < 0.1 * step) > 0.8:
            # Rounded times take turns, such as 33 and 34 ms at 30 Hz. Gaps do not count.
            return 1 / steps[away < 0.5 * step].mean()
    return None


def _hertz(rate):
    return f"{grouped(round(rate)) if rate >= 1000 else number(rate, 4)} Hz"


def _extent(start, stop, epochs=1, place=""):
    """From when to when, with how many gaps, and where the values are."""
    digits = 3 - math.floor(math.log10(stop - start)) if stop > start else 6
    start, stop = (grouped(round(float(t), max(0, digits))) for t in (start, stop))
    parts = [f"{start} to {stop} s"]
    if epochs > 1:
        parts.append(counted(epochs - 1, "gap"))
    return ", ".join([*parts, place] if place else parts)


def _length_bars(lengths):
    """Counts of lengths, the ends of their axis and whether it is logarithmic.

    None if there is nothing to tell apart. A few very long ones share the last bar.
    """
    if len(lengths) < 2 or lengths.max() <= lengths.min() * 1.001:
        return None
    low, high = lengths.min(), max(np.quantile(lengths, 0.97), lengths.min() * 1.001)
    log = high > 8 * low
    values, ends = (np.log10(q) if log else q for q in (lengths, np.array([low, high])))
    ends = tuple(ends.tolist())
    return np.histogram(np.clip(values, *ends), LENGTH_BARS, ends)[0], ends, log


def _place(source):
    """Where the values of a trace are."""
    values = source.d
    mapped = any(isinstance(v, np.memmap) for v in (values, getattr(values, "base", None)))
    return "in memory" if isinstance(values, np.ndarray) and not mapped else "on disk"


class Inspector(ImguiWindow):
    """One view at a time, at the right edge. Closed it takes no room at all."""

    def __init__(self, controls):
        super().__init__()
        self.ui = controls
        self.viewer = controls.viewer
        self.view = None
        self._facts = Facts(controls)
        self._about = {}  # what never changes about a view, by its name
        self._wide = WIDTH
        self._edge = None  # its width when the border was pressed, and the one to go back to
        self._bars = None, None, None  # the last histogram: its data, its axis and the counts
        self._lengths = {}  # the histogram of the lengths of each interval set

    def draw(self):
        """The bar draws this window too, in the order that gestures and lists need."""

    def toggle(self, view=None):
        """Show another view, or close. Without a view take the one clicked last."""
        if self.view is not None and view in (None, self.view):
            self.close()
            return
        view = view or self.viewer.focused
        if view is not None and self.viewer._has_plot(view):
            self.open(view)
        else:
            self.ui.tell_hidden()

    def open(self, view):
        if view is not self.viewer._focused:
            self.ui.steps.free = False
        self.view = view
        self.viewer._focus(view)
        self.fit_size()

    def close(self):
        self.view = None
        self._resize(0)

    def fit_size(self):
        """Leave at least 40 % of a small window to the plots."""
        window = self.viewer.figure.canvas.get_logical_size()[0]
        self._resize(int(min(self._wide, 0.6 * window)))

    def _resize(self, size):
        if size != self.size:  # laying out the figure takes a while
            self.size = size
            self.viewer._arrange()

    def show(self):
        """Draw the open inspector within the bar's pass."""
        if self.view is not None and not self.viewer._has_plot(self.view):
            # Go along with a view that takes up the whole figure.
            full = self.viewer.maximized
            self.open(full) if full is not None else self.close()
        if self.view is None:
            return
        self.fit_size()
        window, colors = imgui.get_io().display_size, self.ui.colors
        x, width, height = window.x - self.size, self.size, window.y - self.ui.size
        imgui.set_next_window_pos((x, 0))
        imgui.set_next_window_size((width, height))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0, 0))
        imgui.push_style_var(imgui.StyleVar_.scrollbar_size, 6)
        imgui.push_style_color(imgui.Col_.window_bg, u32(colors.raised))
        flags = self.window_flags | imgui.WindowFlags_.no_move | imgui.WindowFlags_.no_nav
        if self.ui.pickers.open:  # which stays beside the field that it belongs to
            flags |= imgui.WindowFlags_.no_scroll_with_mouse
        # Each view keeps its own place in a long inspector.
        imgui.begin(f"###inspect{self.ui.view_ids[self.view.name]}", None, flags)
        imgui.pop_style_color()
        imgui.pop_style_var(2)
        top = imgui.get_cursor_screen_pos().y
        self.w = self.ui.widgets
        self.left, self.right, self.at = x + 16, x + width - 14, top + 24
        view = self.view
        self._head(view)
        if view in self.viewer.panels:
            self._panel(view)
        elif view in self.viewer.probe_views:
            self._contacts(view)
        else:
            self._camera(view)
        end = self._facts.draw(view, x, self.at, width, top + height)
        # A border longer than the content would let the inspector scroll past its end.
        self._border(x, min(height, max(top + height, end)))
        imgui.end()

    def _border(self, x, height):
        """The left edge. Drag it, because a wider inspector has room for more columns."""
        imgui.set_cursor_screen_pos((x, 0))
        imgui.invisible_button("###border", (6, height))
        active = imgui.is_item_active()
        if imgui.is_item_activated():
            self._edge = self.size, self._wide
        if imgui.is_item_hovered() and imgui.is_mouse_double_clicked(0):
            self._wide, self._edge = WIDTH, None
        elif active and self._edge is not None:
            window, moved = imgui.get_io().display_size.x, imgui.get_mouse_drag_delta(0, 0).x
            size, self._wide = self._edge  # they differ in a small window
            if moved:
                widest = max(NARROW, min(WIDE, 0.6 * window))
                self._wide = round(_clip(size - moved, NARROW, widest))
        lit = active or imgui.is_item_hovered()
        if lit:
            imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
        colors = self.ui.colors
        ink = colors.muted if lit else colors.divider
        self.ui.widgets.rect(x, 0, 2 if lit else 1, height, ink, 0)

    # What it is.

    def _head(self, view):
        w, colors = self.w, self.ui.colors
        left, right, y = self.left, self.right, self.at
        with w.font(bold=True, size=TITLE):
            room = right - left - (50 if view.has_guides else 24)
            w.text(left, y, fit(view.name, room), colors.bright)
        if view.has_guides:
            on, key = view.guides, self.ui.shortcuts["guide"].label
            tip = "Show names and values only under the pointer" if on else GUIDE
            if on:
                w.face(right - 44, y, 26, True)
            ink = colors.bright if on else None
            ruler = icons.ICON_FA_RULER_VERTICAL
            if w.icon(ruler, f"{tip} ({key})", "guides", right - 31, y, ink=ink):
                self.ui.switch_guides(view)
        if w.icon(icons.ICON_FA_XMARK, "Close the inspector", "close", right - 5, y):
            self.close()
        w.text(left, y + 21, view.type_name, colors.text)
        if view.name not in self._about:
            self._about[view.name] = self._describe(view)
        about, extent = self._about[view.name]
        start = left + text_width(view.type_name) + 8
        w.text(start, y + 21, fit(about(), right - start), colors.hint)
        if extent:
            w.target(view.type_name, "about", left, y + 21, right - left, 20)
            w.tip(extent)
        self.at = y + 54

    def _describe(self, view):
        """A function for the line below the name, which a video completes later, and a tooltip."""
        if view in self.viewer.probe_views:
            shanks = counted(len(view.link.probe.shanks), "shank")

            def about():
                kept, text = view.link.selected.sum(), counted(view.count, view.noun)
                text = text if kept == view.count else f"{grouped(int(kept))} of {text}"
                return f"{text}, {shanks}"

            return about, ""
        if view not in self.viewer.panels:
            times = view.video.t
            rate = _rate(times)

            def about():
                size = view.picture_size
                known = [rate and _hertz(rate), size and "{} × {}".format(*size)]
                return ", ".join(filter(None, known))

            return about, _extent(times[0], times[-1])
        track, place = view.track, ""
        source, support = track.source, track.support
        epochs = len(support)
        if track.kind == "intervals":
            text, epochs = counted(len(source), "interval"), 1
        elif track.kind == "events":
            text = counted(len(source), "event")
            if track.is_group:
                text = counted(len(source), "unit")
                # Counting the spikes of a group on disk would read all of them.
                seconds = source.time_support.tot_length()
                if seconds:
                    spikes = round(float(source.rates.sum() * seconds))
                    text += f", {counted(spikes, 'spike')}"
        else:
            rate = _rate(source.t)
            text = _hertz(rate) if rate else counted(len(source), "sample")
            if track.is_frame:
                text = f"{counted(len(track.labels), view.noun)}, {text}"
            place = _place(source)
        extent = place
        if len(support):
            extent = _extent(support[0, 0], support[-1, 1], epochs, place)
        return (lambda: text), extent

    # How it looks. Each part draws its lines and moves on.

    def _row(self, label, gap=LINE):
        """Write the word of a line. Return the place and width of its control."""
        y = self.at
        with self.w.font(size=NAME):
            self.w.text(self.left, y, label, self.ui.colors.hint)
        self.at += gap
        return self.left + LABEL, y, self.right - self.left - LABEL

    def _switch(self, text, role, on):
        y = self.at
        self.at += 28
        return self.w.switch(text, role, on, self.left, y, self.right - self.left)

    def _drop(self, view, text, kind, items, x, y, room, **options):
        """A field that opens a list. `items` yields all of them, whatever is typed."""
        pickers = self.ui.pickers

        def find(typed):
            return search(list(items()), typed)

        opened = pickers.opened(kind, view.name)
        if self.w.field(text, kind, x, y, room, opened=opened):
            rect = x, y - HEIGHT / 2, room, HEIGHT
            pickers.list((kind, view.name), view, rect, find, **options)

    def _groups(self, view, *groups, begun=False):
        """What is shown, how it looks and what other views have to do with it.

        Every view has them in this order, with a line between two that are not empty. The
        first has `begun` if a part of it is drawn already.
        """
        drawn = False  # whether the next group needs a line above it
        for parts in groups:
            start = self.at
            if drawn:
                self.at += 11
            top = self.at
            for part in parts:
                part(view)
            empty = self.at == top
            if empty:
                self.at = start
            elif drawn:
                self.w.line(self.left, start - 9, self.right - self.left)
            drawn = drawn or begun or not empty

    def _panel(self, view):
        # A trace that only lies over other plots has their range.
        own = view.visible
        begun = view.track.is_frame and own
        if begun:
            self._looks(view)  # first, because a click changes what there is to set
        shown, looks, links = [], [self._color], []
        if view.state is not None:
            self._groups(view, [self._path], [*looks, self._sizes], begun=begun)
            return
        if view.heatmap:
            shown.append(self._values)
            looks.append(self._map_range)
        elif view.track.kind == "trace" and not view.areas and own:
            shown.append(self._range)
        elif view.track.kind == "intervals":
            shown += self._labels, self._length, self._label_list
            links.append(self._elsewhere)
        shown.append(self._order)
        looks.append(self._sizes)
        if view.track.kind == "intervals":
            looks.append(self._names)
        links.append(self._probe)
        if own:
            links.append(self._overlays)
        self._groups(view, shown, looks, links, begun=begun)

    def _looks(self, view):
        """The ways to draw a frame. Areas need rows that add up to one."""
        names = ["Traces", "Image"]
        if view.track.shares:
            names.append("Areas")
        if len(view.track.state_columns) > 1:
            names.append("Path")
        left, y, width = self.left, self.at, self.right - self.left
        self.at += 33
        chosen = self.w.choice("look", names, names.index(view.view_type), left, y, width)
        if chosen is not None:
            self.viewer._set_look(view, names[chosen].lower())

    def _color(self, view):
        """What the colors follow, and the color or the map itself."""
        w, pickers = self.w, self.ui.pickers
        sources = pickers.sources(view)
        if not sources:
            return
        # A list shows its choices in the plots at once. The words here wait for a click.
        rule, paint = view.chosen, view.paint
        by = view.follows(view.look, rule)
        x, y, width = self._row("Color")
        button = width
        # The contacts of a probe have their colors from the view of the input that they show.
        host = view.host if view in self.viewer.probe_views else None
        if len(sources) > 1:
            button = 57 if host is None or host.look == "rows" else -5
            opened = pickers.opened("sources", view.name)
            # The labels are named on a line of their own.
            labels = view in self.viewer.panels and view.track.groups and rule.by is None
            text = "As labels" if labels else sources[by]
            room = width - button - 5
            if w.field(text, "source", x, y, room, opened=opened):
                pickers.open_sources(view, (x, y - HEIGHT / 2, room, HEIGHT))
            x += room + 5
        if button < 0:
            return  # an image has other colors than its rows
        if host is not None:
            view, rule = host, host.chosen
            by = view.follows(view.look, rule)
        single = by == ONE
        clicked, hot = w.target("Color", "color", x, y, button)
        key = ("color", view.name, None) if single else ("map", view.name)
        hot = hot or pickers.opened(*key)
        w.face(x, y, button, hot)
        strip = button - 16
        if len(sources) < 2:
            strip = 26 if single else min(70, button - 84)
            name = "auto" if single else paint.map.name
            if single and rule.color:
                name = color_name(rule.color)
            ink = self.ui.colors.bright if hot else self.ui.colors.text
            w.text(x + strip + 16, y, fit(name, button - strip - 42), ink)
            w.arrow(x + button - 12, y, hot)
        w.strip(used_colors(paint), x + 8, y, strip)
        imgui.set_item_tooltip("Pick a color" if single else "Pick a color map")
        if clicked:
            rect = self.left + LABEL, y - HEIGHT / 2, width, HEIGHT
            pickers.color(view, rect) if single else pickers.open_map(view, rect)

    def _range(self, view):
        """The ends of a trace or the range that rows share, else the gain of their own fits."""
        w, viewer, scale = self.w, self.viewer, view.scale
        several = len(view.track.labels) > 1
        apart = several and scale.independent
        x, y, width = self._row("Gain" if apart else "Range")
        width -= 31
        half = scale.spacing / 2
        ends = scale.center - half, scale.center + half
        own = scale.locked or scale.gain != 1
        known = scale.known  # before a value has loaded, a range can only be typed
        if apart:
            text = f"{scale.gain:.3g}×"
            changed, gain = w.knob(
                "",
                "gain",
                text,
                scale.gain,
                lambda held, pixels: held * math.exp(pixels / 80),
                x,
                y,
                width,
                own=scale.gain != 1,
            )
            if changed and gain is None:
                view.free_range()
            elif changed and gain > 0:
                view.set_gain(gain)
        elif several:
            middle = "" if abs(scale.center) < 1e-3 * half else f"{within(scale.center, half)} "
            text = f"{middle}±{within(half, 2 * half)} {view.value_unit}".rstrip()
            changed, new = w.knob(
                "",
                "range",
                text if known else "auto",
                half,
                lambda held, pixels: held * math.exp(-pixels / 90) if known else held,
                x,
                y,
                width,
                own=own,
            )
            if changed and new is None:
                view.free_range()
            elif changed and new > 0 and scale.centered:
                # No two limits suit all rows. A gain on the range they have now does the same.
                viewer.set_scale(view.name, locked=True, gain=scale.span / 2 / new)
            elif changed and new > 0:
                viewer.set_scale(view.name, limits=(scale.center - new, scale.center + new))
        else:
            changed, new = w.knobs("range", ends, x, y, width, own=own, known=known)
            if changed and new is None:
                view.free_range()
            elif changed:
                viewer.set_scale(view.name, limits=new)
        glyph = icons.ICON_FA_LOCK if scale.locked else icons.ICON_FA_LOCK_OPEN
        tip = "Follow the data again" if scale.locked else "Keep this range"
        ink = self.ui.colors.bright if scale.locked else None
        if w.icon(glyph, tip, "lock", x + width + 19, y, ink=ink):
            if scale.locked:
                view.free_range()
            else:
                viewer.set_scale(view.name, "independent" if apart else "shared", locked=True)
        if several:
            x, y, width = self._row("Scale")
            chosen = w.choice(
                "scale", ("Shared", "Per row"), int(scale.independent), x, y, width
            )
            if chosen is not None:
                viewer.set_scale(view.name, ("shared", "independent")[chosen])

    def _values(self, view):
        """What a cell of an image shows."""
        if view.track.shares:
            return
        x, y, width = self._row("Values")
        now = STATISTICS.index(view.statistic)
        chosen = self.w.choice("values", ("Mean", "RMS"), now, x, y, width)
        if chosen is not None:
            self.viewer._set_cells(HeatmapLayer, view, view.columns, STATISTICS[chosen])

    def _map_range(self, view):
        """Where the values of an image lie and which of them the map covers."""
        self.at += 6
        x, y, width = self._row("Range", 50)
        if view.primary.data is not None and view.paint.limits is not None:
            self._spread(view, x, y, width)
        else:  # no value has loaded so far
            self.w.middle(x, y + 27, width, "auto", self.ui.colors.hint)

    def _spread(self, view, x, y, width):
        """Where the loaded values lie. The handles are the ends of the map."""
        w, paint = self.w, view.paint
        limits = tuple(map(float, paint.limits))
        both = np.array([limits, paint.fitted or limits])
        # The ends stay in place during a drag, whatever loads meanwhile.
        ends = w.held_ends("spread") or (both.min(), both.max())
        turns = full_turn(paint)
        counts = self._counts(view.primary.data, ends, view.track.shares, turns)
        rule = view.chosen
        left, room = w.between(limits, ends, x, width)
        middles = (np.arange(48) + 0.5) / 48  # of the steps of the strip
        colors = paint.at(limits[0] + (limits[1] - limits[0]) * middles)
        w.strip([u32(color) for color in colors], left, y + 11, room, 4)
        new = w.histogram(
            "Range", "spread", counts, ends, limits, x, y, width, handles=not turns
        )
        if new != limits:
            self.viewer._set_rule(view, rule.with_limits(VALUE, new))
        ink = self.ui.colors.bright if VALUE in rule.limits else self.ui.colors.text
        w.middle(x, y + 27, width, f"{between(limits)} {view.value_unit}".rstrip(), ink)

    def _counts(self, data, ends, dense, turns):
        """Counts of the loaded values between two ends, from a part if there are many."""
        last, key, counts = self._bars
        if last is not data or key != (ends, turns):
            step = max(1, data.values.size // 20_000)
            values = data.values[::step][data.valid[::step]]
            if turns:
                values = ends[0] + (values - ends[0]) % (ends[1] - ends[0])
            counts, _ = np.histogram(np.clip(values, *ends), BARS, ends)
            # Most of a density is close to zero and would hide the rest.
            counts = np.log1p(counts) if dense else counts
            self._bars = data, (ends, turns), counts
        return counts

    def _path(self, view):
        """The columns, the angle in 3D, how much of the path to draw and how to look at it."""
        w, viewer, reader = self.w, self.viewer, view.state.reader
        apply = partial(viewer.set_state_space, view.name, **view.state.options)
        names, columns = view.track.row_names, view.track.state_columns

        def choices(axis):
            """Choosing the column of another axis swaps the two."""
            now = reader.indices
            held = now[axis] if axis < len(now) else None
            if axis == 2:
                yield Item("None", partial(apply, z=None, angle=None), held is None)
            angle = {"angle": view.angle} if axis == 2 and held is None else {}
            for i in columns:
                if held is None and i in now:
                    continue  # there is nothing to swap it for
                new = [held if k == i else k for k in now]
                new[axis:] = [i, *new[axis + 1 :]]
                labels = dict(zip("xyz", (view.track.labels[k] for k in new)))
                yield Item(names[i], partial(apply, **labels, **angle), i == held)

        for axis, word in enumerate("XYZ"[: len(columns)]):
            text = names[reader.indices[axis]] if axis < len(reader.indices) else "None"
            items = partial(choices, axis)
            self._drop(view, text, word, items, *self._row(word), hint="Search columns")
        if len(reader.indices) == 3:
            self._angle(view, apply)
        x, y, width = self._row("Trail")
        trail = reader.trail
        shown = viewer.span if trail is None else trail
        text = "visible window" if trail is None else visible_time(trail) if trail else "none"
        longest = viewer.stop - viewer.start

        def stretch(held, pixels):
            # A trail of nothing begins with a little of the window.
            held = held or 0.01 * viewer.span * (pixels > 0)
            return float(f"{held * math.exp(pixels / 60):.2g}")

        changed, new = w.knob(
            "",
            "trail",
            text,
            shown,
            stretch,
            x,
            y,
            width,
            own=trail is not None,
        )
        if changed and new is None:
            apply(trail=None)
        elif changed and new >= 0:
            apply(trail=min(new, longest))
        reference, support = reader.reference, reader.support
        whole = "The whole recording"

        def behind():
            yield Item("Nothing", partial(apply, reference=None), reference is None)
            yield Item(whole, partial(apply, reference=support), reference is support)
            in_view = partial(apply, reference=viewer._window.interval())
            yield Item("What is in view now", in_view)
            for track in viewer.intervals:
                on = reference is track.source
                yield Item(track.name, partial(apply, reference=track.source), on, "intervals")

        known = {id(None): "Nothing", id(support): whole}
        known |= {id(track.source): track.name for track in viewer.intervals}
        if id(reference) not in known:
            ends = [*reference.start[:1], *reference.end[-1:]]
            known[id(reference)] = _extent(*ends, len(reference)) if ends else "No intervals"
        text = known[id(reference)]
        self._drop(view, text, "behind", behind, *self._row("Behind"))
        equal = view.state.options["equal_aspect"]
        every = "all" if len(reader.indices) == 3 else "both"
        if self._switch(f"Equal scale on {every} axes", "equal", equal):
            apply(equal_aspect=not equal)
        follows = view.state.options["follow"]
        if self._switch("Follow the current point", "follow", follows):
            apply(follow=not follows)
        imgui.set_item_tooltip("A closer view moves along with it")

    def _angle(self, view, apply):
        """From where the box of a path in 3D is seen. A drag over the plot does the same."""
        x, y, width = self._row("Angle")
        now, half = view.state.angle, (width - 5) / 2
        own = view.state.options["angle"] is not None
        for k, name in enumerate(("Turn", "Tilt")):
            changed, new = self.w.knob(
                name,
                name.lower(),
                f"{round(now[k])}°",
                now[k],
                lambda held, pixels: held + pixels / 2,
                x + k * (half + 5),
                y,
                half,
                own=own,
            )
            if changed and new is None:
                apply(angle=None)
            elif changed:
                turned = [*now[:k], new, *now[k + 1 :]]
                apply(angle=(turned[0], _clip(turned[1], -90, 90)))

    def _labels(self, view):
        """Which field names the intervals, and whether each name has its own row."""
        viewer, groups = self.viewer, view.track.groups
        now = groups.name if groups else None
        names = [name for name, field in view.fields.items() if field.labeling]
        if now is not None and now not in names:
            names.append(now)
        if not names:
            return
        apart = bool(groups) and groups.separate

        def items():
            group = partial(viewer.group_intervals, view.name, named=view.named)
            yield Item("None", partial(group, None), now is None)
            for name in names:
                hint = counted(len(view.fields[name].groups[1]), "label")
                yield Item(name, partial(group, name, separate=apart), name == now, hint)

        self._drop(view, now or "None", "labels", items, *self._row("Labels"))
        if groups and self._in_rows(view):
            x, y, width = self._row("Rows")
            chosen = self.w.choice("rows", ("One", f"By {now}"), int(apart), x, y, width)
            if chosen is not None:
                viewer.group_intervals(view.name, now, separate=bool(chosen), named=view.named)

    def _in_rows(self, view):
        """Whether these intervals have rows and names anywhere, and do not just shade data."""
        panels = self.viewer.time_panels
        return any(p.track.kind == "intervals" and view.name in p.layers for p in panels)

    def _length(self, view):
        """How long the intervals take. The handles leave out shorter and longer ones."""
        viewer, track, w = self.viewer, view.track, self.w
        if view.name not in self._lengths:
            self._lengths[view.name] = _length_bars(track.support[:, 1] - track.support[:, 0])
        bars = self._lengths[view.name]
        if bars is None:
            return
        counts, ends, log = bars
        everything = 0.0, math.inf
        now = track.lengths or everything
        limits = tuple(
            _clip(math.log10(max(value, 1e-9)) if log else value, *ends) for value in now
        )

        def rounded(length):
            """With as many digits as the pointer can tell apart."""
            return float(f"{length:.3g}" if log else within(length, ends[1] - ends[0]))

        self.at += 6
        x, y, width = self._row("Length", 50)
        w.rect(x, y + 9, width, 4, self.ui.colors.surface, 0)
        new = w.histogram("Length", "lengths", counts, ends, limits, x, y, width)
        if new is None:
            viewer.show_lengths(view.name)
        elif new != limits:
            chosen = list(now)
            for k, value in enumerate(new):
                if value == limits[k]:
                    continue  # what was not dragged stays exactly as it is
                if value == ends[k]:
                    # It stands for everything beyond it, such as a few very long ones.
                    chosen[k] = everything[k]
                else:
                    chosen[k] = rounded(10**value if log else value)
            viewer.show_lengths(view.name, *chosen)
        if track.lengths is None:
            text, ink = "any length", self.ui.colors.text
        else:
            shortest, longest = track.lengths  # a drag may just have changed them
            low, high = (grouped(float(f"{length:.6g}")) for length in track.lengths)
            if not shortest:
                text = f"up to {high} s"
            elif longest == math.inf:
                text = f"from {low} s"
            else:
                text = f"{low} to {high} s"
            ink = self.ui.colors.bright
        w.middle(x, y + 27, width, text, ink)

    def _order(self, view):
        """What sorts the columns, and whether distances say how far apart the rows are.

        The heads of the table sort units, so these need no list of their fields.
        """
        w, facts = self.w, self._facts
        fields = {name: field for name, field in view.fields.items() if field.plain}
        if view.track.is_frame and view.count > 1 and not view.graded and fields:
            x, y, width = self._row("Sort")

            def items():
                given = partial(view.sort_by, None, None, view.scaled)
                yield Item("As given", given, view.sort_field is None)
                for name, field in fields.items():
                    choose = partial(view.sort_by, name, view.descending, view.scaled)
                    yield Item(name, choose, name == view.sort_field, field.summary)

            text = view.sort_field or "As given"
            self._drop(view, text, "sort", items, x, y, width - 31, hint="Search fields")
            right, down = x + width, view.down
            ink = self.ui.colors.bright if down or view.sort_field else None
            w.face(right - 26, y, 26, False)
            arrow, tip = facts.arrow(down), "Turn the order around"
            if w.icon(arrow, tip, "turn", right - 13, y, ink=ink, size=10):
                turned = None if down else True  # None leaves it to viz again
                view.sort_by(view.sort_field, turned, view.scaled)
        if view.heatmap and view.scale_option is not None:
            chosen = self._placed(view.graded)
            if chosen is not None:
                self.viewer.set_heatmap(view.name, statistic=view.statistic, scale=chosen)
        elif view.track.is_group and view.count > 1:
            # The numbers that the table shows come first. The line is there before one of them
            # sorts, or a click on its head would move the table.
            numbers = [name for name in (*view.shown_fields, *fields) if name in fields]
            numbers = [name for name in numbers if fields[name].measured]
            chosen = self._placed(view.axis is not None) if numbers else None
            if chosen is not None:
                by = view.sort_field
                if chosen and view.scale_option is None:
                    by = numbers[0]
                view.sort_by(by, view.descending, chosen)

    def _placed(self, scaled):
        """The line for rows in order or on a scale. Return a new choice, or None."""
        chosen = self.w.choice(
            "placed", ("In order", "On a scale"), int(scaled), *self._row("Rows")
        )
        return None if chosen is None else bool(chosen)

    def _sizes(self, view):
        """Factors on the automatic sizes, so that these go on following the plot."""
        marks = view.marks
        names = [name for name in view.sizes if name != "shape"]
        if not names:
            return

        def change(name, value):
            self.viewer._set_marks(view, **{name: value})

        x = self.left

        if "shape" in view.sizes:

            def shapes():
                for shape in SHAPES:
                    choose = partial(change, "shape", shape)
                    yield Item(shape.capitalize(), choose, shape == marks.shape)

            text = marks.shape.capitalize()
            self._drop(view, text, "shape", shapes, x, self.at, 58, width=110)
            x += 63
        needs = {
            name: text_width(name.capitalize()) + text_width("auto") + 17 for name in names
        }
        # A narrow inspector needs a second line for them.
        lines, room = [[]], self.right - x
        for name in names:
            if lines[-1] and room < needs[name]:
                lines.append([])
                room = self.right - self.left
            lines[-1].append(name)
            room -= needs[name] + 5
        for line in lines:
            spare = self.right - x - 5 * (len(line) - 1) - sum(needs[name] for name in line)
            for name in line:
                width = needs[name] + spare / len(line)
                self._factor(name, marks, change, x, width)
                x += width + 5
            x = self.left
            self.at += LINE

    def _factor(self, name, marks, change, x, width):
        """One factor, which is 1 as long as it is automatic. An opacity goes up to 1."""
        value, share = getattr(marks, name), name == "opacity"
        text = "auto" if value == 1 else f"{value:.2g}{'×' * (not share)}"

        def move(held, pixels):
            if share:
                new = bounded(held + pixels / 140, held, 0.1, 1.0)
            else:
                new = bounded(held * math.exp(pixels / 80), held, *SIZES)
            return 1.0 if abs(new - 1) < 0.04 else new

        own = value != 1
        changed, new = self.w.knob(
            name.capitalize(), name, text, value, move, x, self.at, width, own=own
        )
        if changed and new is None:
            change(name, 1.0)
        elif changed and 0 < new <= (1 if share else math.inf):
            change(name, new)

    def _label_list(self, view):
        """Every label with its color and count. A click hides or shows its intervals."""
        viewer, groups = self.viewer, view.track.groups
        if not groups:
            return
        if len(groups.names) <= LISTED:
            for k in range(len(groups.names)):
                self._label(view, groups, k)
            self.at += 4
            return
        text = f"{grouped(groups.n_visible)} of {grouped(len(groups.names))} labels"

        def items():
            swatches = view.primary.group_colors
            for k, name in enumerate(groups.names):
                colors = () if swatches is None else [u32(swatches[k])]
                yield Item(
                    name,
                    partial(self._toggle_label, view.track, k),
                    bool(groups.shown[k]),
                    grouped(groups.counts[k]),
                    colors=colors,
                )

        def foot(x, y, width):
            if self.ui.widgets.button("Show all", "all", x + 8, y + 18, 76):
                viewer._show_label(view.track, None, True)
            if self.ui.widgets.button("Hide all", "none", x + 89, y + 18, 76):
                viewer._show_label(view.track, None, False)

        x, y, width = self.left, self.at, self.right - self.left
        self.at += LINE
        self._drop(
            view,
            text,
            "shown",
            items,
            x,
            y,
            width,
            hint="Search labels",
            several=True,
            foot=foot,
            valid=lambda: view.track.groups is groups,
        )

    def _names(self, view):
        """Whether the labels are written on the intervals."""
        if self._in_rows(view) and self._switch("Names on the intervals", "names", view.named):
            view.named = not view.named

    def _elsewhere(self, view):
        """Where else in the window these intervals are."""
        viewer = self.viewer
        others = [p for p in viewer.time_panels if p is not view]
        can = others and viewer._shown(view)
        if can and self._switch("Shade the other views", "shade", view.shades):
            viewer.shade(view.name, not view.shades)

    def _label(self, view, groups, k):
        w, colors, y, name = self.w, self.ui.colors, self.at, groups.names[k]
        left, right = self.left, self.right
        self.at += 24
        shown, swatches = bool(groups.shown[k]), view.primary.group_colors
        indent = 0
        if swatches is not None:
            indent, place = 18, (groups.name, k)
            color, alpha = swatches[k], 1.0 if shown else 0.35
            self.ui.pickers.swatch(view, name, f"label{k}", left, y, color, place, alpha)
        start = left + indent if indent else left - 6
        clicked, hot = w.target(name, f"show{k}", start, y, right + 6 - start)
        if hot:
            w.rect(start, y - 12, right + 6 - start, 24, colors.hover)
        imgui.set_item_tooltip(f"{'Hide' if shown else 'Show'}. Alt-click shows only this one")
        count = grouped(groups.counts[k])
        room = right - 34 - text_width(count) - left - indent
        with w.font(size=NAME):
            w.text(left + indent, y, fit(name, room), colors.text if shown else colors.muted)
        w.text(right - 26, y, count, colors.hint, right=True)
        eye = icons.ICON_FA_EYE if shown else icons.ICON_FA_EYE_SLASH
        w.glyph(right - 7, y, eye, colors.hint if shown else colors.muted, 11)
        if clicked:
            self._toggle_label(view.track, k)

    def _toggle_label(self, track, k):
        """Hide or show a label. With Alt keep only this one, or bring all of them back."""
        show, groups = partial(self.viewer._show_label, track), track.groups
        if not imgui.get_io().key_alt:
            show(k, not groups.shown[k])
        elif groups.shown[k] and groups.n_visible == 1:
            show(None, True)
        else:
            show(None, False)
            show(k, True)

    def _probe(self, view):
        """The view of the contacts behind these rows, and whether they follow it."""
        viewer = self.viewer
        link = viewer._probe_for.get(view.name)
        if link is None:
            return
        probe = viewer.views[link.probe.name]
        x, y, width = self._row("Probe")
        follows = view.name in link.targets
        if self.w.switch("", "follow", follows, self.right - 26, y, 26):
            viewer._select_probe(link, link.selected, link.step, link.targets ^ {view.name})
        imgui.set_item_tooltip("Rows follow the probe")
        if self.w.button(probe.name, "probe", x, y, width - 38):
            if not probe.visible:
                viewer.maximize()
                viewer.show(probe.name)
            self.open(probe)

    def _contacts(self, view):
        self._groups(view, [self._input, self._kept], [self._color, self._turned], [self._followers])

    def _input(self, view):
        """The input whose rows a probe shows."""
        if len(view.inputs) < 2:
            return
        x, y, width = self._row("Shows")
        text = view.shown.name if view.shown else "None"
        opened = self.ui.pickers.opened("inputs", view.name)
        if self.w.field(text, "input", x, y, width, opened=opened):
            self.ui.pickers.open_inputs(view, (x, y - HEIGHT / 2, width, HEIGHT))

    def _kept(self, view):
        """Which contacts of a probe are kept."""
        w, viewer, link = self.w, self.viewer, view.link
        if len(link.shanks) > 1:
            x, y, width = self._row("Shanks")
            # Each is as wide as the longest name. Those that do not fit go to further lines.
            longest = max(w.width(str(key), bold=True) for key in link.shanks)
            step = min(width, max(longest + 11, min(34, width / len(link.shanks))))
            across = int(width / step + 1e-6)
            for k, (key, sites) in enumerate(link.shanks.items()):
                down, right = divmod(k, across)
                place = x + right * step, y + down * 28
                on = bool(link.selected[sites].any())
                if w.button(str(key), f"shank{k}", *place, step - 3, on=on):
                    self.ui.keep_shank(view, key, more=True)
            self.at += (len(link.shanks) - 1) // across * 28
        if link.frames:
            x, y, width = self._row("Every")
            now = STEPS.index(link.step) if link.step in STEPS else -1
            chosen = w.choice("every", tuple(map(str, STEPS)), now, x, y, width)
            if chosen is not None:
                viewer._select_probe(link, link.selected, STEPS[chosen], link.targets)

    def _turned(self, view):
        """Whether a probe stands or lies, or does what suits its place."""
        x, y, width = self._row("Orientation")
        now = ORIENTATIONS.index(view.orientation)
        names = [name.capitalize() for name in ORIENTATIONS]
        chosen = self.w.choice("orientation", names, now, x, y, width)
        if chosen is not None:
            self.viewer.set_orientation(view.link.probe, ORIENTATIONS[chosen])

    def _followers(self, view):
        """The views whose rows go along with the contacts of a probe."""
        link = view.link
        with self.w.font(size=NAME):
            self.w.text(self.left, self.at, "Views that follow it", self.ui.colors.hint)
        self.at += 28
        for name in link.contacts:
            if self._switch(name, f"follow {name}", name in link.targets):
                targets = link.targets ^ {name}
                self.viewer._select_probe(link, link.selected, link.step, targets)

    def _overlays(self, view):
        """What lies on this plot besides its own data, and what else could."""
        viewer = self.viewer
        layers = [layer for layer in view.time_layers if layer is not view.primary]
        for k, layer in enumerate(layers):
            self._overlay(view, layer, "" if k else "On top")
        free = [
            source
            for source in viewer.panels
            if source.name not in view.layers and viewer._layer_option(view, source)[1] is None
        ]

        def items():
            for source in free:
                choose = partial(viewer.add_layer, view.name, source=source.name)
                yield Item(source.name, choose, hint=source.type_name)

        if free:
            place = self._row("" if layers else "On top")
            self._drop(view, "Add", "add", items, *place, hint="Search")
        targets = view.jump_targets
        if len(targets) > 1:

            def sets():
                for track in targets:
                    choose = partial(viewer.select_interval, view.name, track.name)
                    yield Item(track.name, choose, track is view.interval)

            place = self._row("Loop over")
            self._drop(view, view.interval.name, "jump", sets, *place)

    def _overlay(self, view, layer, word):
        """One layer: its color, its name, which opens it, and what can be done with it."""
        w, colors, viewer, owner = self.w, self.ui.colors, self.viewer, layer.owner
        x, y, width = self._row(word)
        right = x + width
        # An input that is an image in its own view has only the colors of that to choose.
        if layer.color is not None and owner.look == "rows":
            role = f"layer {layer.name}"
            self.ui.pickers.swatch(owner, owner.name, role, x, y, layer.color)
        else:
            w.strip(used_colors(layer.paint, 5), x, y, 10)
        icons_at = right - 5
        cross, role = icons.ICON_FA_XMARK, f"off {layer.name}"
        if w.icon(cross, "Take it off", role, icons_at, y, width=22) and w.once:
            viewer.remove_layer(view.name, layer.name)
            return
        icons_at -= 22
        eye = icons.ICON_FA_EYE if layer.visible else icons.ICON_FA_EYE_SLASH
        tip = "Hide it here" if layer.visible else "Show it here"
        if w.icon(eye, tip, f"eye {layer.name}", icons_at, y, width=22):
            viewer.set_layer_visible(view.name, layer.name, not layer.visible)
        icons_at -= 22
        room = icons_at + 8 - (x + 18)
        clicked, hot = w.target(layer.name, f"open {layer.name}", x + 14, y, room + 4)
        imgui.set_item_tooltip("Open its inspector")
        ink = colors.bright if hot else colors.text if layer.visible else colors.muted
        with w.font(size=NAME):
            w.text(x + 18, y, fit(layer.name, room), ink)
        if clicked and w.once:
            self.open(owner)

    def _camera(self, view):
        self._groups(view, [self._parts], [self._color, self._sizes])

    def _parts(self, view):
        """Which marks of the body parts lie on a video."""
        if view.points is None:
            return
        if self._switch("Points", "points", view.show_points):
            view.show_points = not view.show_points
        if view.connections is None:
            return
        if self._switch("Links", "links", view.show_connections):
            view.show_connections = not view.show_connections
