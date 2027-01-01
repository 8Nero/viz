"""What the arrows step through, which row comes next and what L loops."""

import numpy as np

from ..data.adapters import neighbor
from ..style.scales import grouped, visible_time


class Steps:
    """Act on the selection first and then on the focused view, without a look at the pointer."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.free = False  # whether the arrows move through time until the next click or Tab
        self._rows = {}  # what was selected last in each view

    @property
    def target(self):
        """The view whose spikes, events, intervals or frames come next, or None for the time.

        A group needs a selected unit that is on show.
        """
        viewer, view = self.viewer, self.viewer.selected
        if viewer.range is not None:
            return None
        if view is None or not viewer._in_sight(view):
            view = None if self.free else viewer.focused
        if view is None or view in viewer.probe_views:
            return None
        if view not in viewer.panels:
            return view
        if view.track.kind == "intervals":
            return view if view.track.has_visible_intervals else None
        events = view.track.kind == "events"
        return view if events and (not view.has_rows or view.picked_row is not None) else None

    @property
    def line(self):
        """The trace of the focused view while each of its samples has a dot, or None."""
        viewer = self.viewer
        view = viewer.focused
        if self.free or view not in viewer.time_panels or view.track.kind != "trace":
            return None
        layer = view.primary
        return None if view.primary.fills or not (layer.drawn and layer.spaced) else layer

    def _beside(self, forward):
        """The next or previous sample of that trace, or None beyond a quarter of the window."""
        viewer, layer = self.viewer, self.line
        if layer is None or viewer.range is not None:
            return None
        t = neighbor(layer.track.source.t, viewer.time, forward)
        return t if t is not None and abs(t - viewer.time) <= viewer.span / 4 else None

    def nearest(self, t):
        """The time of the closest sample in the focused view while each has a dot, else t."""
        layer = self.line
        sample = layer and layer.track.nearest_sample(layer.data, t)
        return float(sample[0]) if sample and layer.data.window.holds(sample[0]) else t

    @property
    def label(self):
        """The same in a few words, such as "unit 5", "trials 4", "frame 528" or "2.5 s"."""
        viewer, view = self.viewer, self.target
        if view is None and any(self._beside(on) is not None for on in (True, False)):
            return "sample"
        if view is None:
            return visible_time(viewer.span / 4)
        if view not in viewer.panels:
            index = view.video.index_at(viewer.time)
            return "frame" if index is None else f"frame {grouped(index)}"
        name = "unit" if view.has_rows else view.name
        return name if view.told is None else f"{name} {view.row_name(view.told)}"

    @property
    def stops(self):
        """All views in the order of the layout, then hidden ones with something to step to.

        Those are events and intervals on top of another view, behind it or in the bar.
        """
        viewer, views = self.viewer, self.viewer.views
        shown = [views[name] for name in viewer.layout.shown]
        return shown + [q for q in viewer.panels if q not in shown and self._stops_at(q)]

    def _stops_at(self, panel):
        track = panel.track
        timed = track.kind in ("events", "intervals") and not track.is_group
        return timed and track.has_visible_intervals and self.viewer._in_sight(panel)

    def leave(self, view):
        """Keep what is selected in a view that loses the selection, for `cycle`."""
        self._rows[view.name] = view.picked

    def cycle(self, forward):
        """Go to the next of these views, which the keys and an open inspector then act on.

        A view that fills the window makes room for it. A group starts with the unit that was
        selected there before, else with the top one.
        """
        viewer = self.viewer
        stops, here = self.stops, viewer.focused
        step = 1 if forward else -1
        # Without a view to go on from, begin at the first or at the last one.
        at = stops.index(here) if here in stops else -1 if forward else 0
        view = stops[(at + step) % len(stops)]
        viewer._select()
        if viewer.maximized and viewer._shown(view):
            viewer.maximize(view.name)
        viewer.controls.focus(view)
        if view in viewer.panels and view.track.is_group and len(view.order):
            row = self._rows.get(view.name)
            viewer._select(view, row if row in view.order else int(view.order[0]))

    def release(self):
        """Let go of what is selected and give the arrows back to the time."""
        self.viewer._select()
        self.free = True

    def step(self, forward):
        """Go to the next or the previous one. The selection and a loop around it go along."""
        viewer, view = self.viewer, self.target
        if view is None:
            t = self._beside(forward)
            if t is None:
                self.slide(0.25 if forward else -0.25)
            else:
                self._glide(t)
        elif view not in viewer.panels:
            t = view.video.step(viewer.time, forward)
            if t is not None:
                viewer.seek(t)
        elif view.has_rows:
            viewer._step_unit(view, forward)
        else:
            t = view.track.neighbor(viewer.time, forward)
            if t is not None:
                self._take(view, view.track.position_at(t), viewer.seek, t)

    def bound(self, forward):
        """Go to the next start or end in the focused view, or to the one before.

        Those are of its intervals, or of the epochs that its samples or events were recorded in.
        """
        viewer, view = self.viewer, self.viewer.focused
        found = viewer.controls.timeline.stamps[view.name].edge(viewer.time, forward)
        if found is None:
            return
        t, position = found
        if position is None:
            viewer.jump(t)
        else:
            self._take(view, position, viewer.jump, t)

    def _take(self, view, position, go, t):
        """Go to a time and select what is there. A loop around the last interval comes along."""
        viewer = self.viewer
        picked = viewer._picked_interval
        looped = picked is not None and picked == viewer.loop
        go(t)
        viewer._select(view, position)
        if looped:
            viewer.loop = viewer._picked_interval

    def slide(self, share):
        """Move the cursor and the window on by a share of the window, wherever the cursor is."""
        self._glide(self.viewer.time + share * self.viewer.span)

    def _glide(self, t):
        """Move the cursor to a time, and the window by no more than that."""
        viewer, step = self.viewer, t - self.viewer.time
        seen, center = viewer._window.in_view, viewer.center
        viewer.seek(t, viewer.span)
        # The window waits until the cursor gets to its place, as in playback. It never goes
        # further than the step, which would skip data, and never back. A window that the user
        # has moved away from the cursor goes on from there.
        low, high = sorted((center, center + step))
        viewer._pan(min(high, max(low, viewer.center)) if seen else center + step)

    def choose(self, down):
        """Select the row below or above in the focused view, or its first or last one."""
        viewer, view = self.viewer, self.viewer.focused
        if view is None or not view.has_rows or view in viewer.spatial_panels:
            return
        rows = view.order
        if not len(rows):
            return
        here = np.flatnonzero(rows == view.picked)
        if not len(here):
            row = 0 if down else -1
        else:
            row = min(max(here[0] + (1 if down else -1), 0), len(rows) - 1)
        viewer._select(view, int(rows[row]))

    def toggle_loop(self):
        """Stop looping, or loop what is selected, the interval at the cursor or the window."""
        viewer = self.viewer
        if viewer.loop is not None:
            viewer.loop = None
            return
        bounds = viewer.range or viewer._picked_interval or self._interval_here()
        start, stop = bounds or viewer._window.bounds
        start, stop = max(start, viewer.start), min(stop, viewer.stop)
        if start < stop:
            viewer.loop = start, stop
            if not start <= viewer.time < stop:  # playback runs on from the end of a loop
                viewer.seek(start)

    def _interval_here(self):
        """Select the interval at the cursor and return its ends, or None without one.

        The focused view comes first, then the set in the bar and then the others.
        """
        viewer, view = self.viewer, self.viewer.focused
        own = view.interval if view in viewer.time_panels else None
        bar = viewer.controls.timeline.bar
        near = [track for track in viewer.intervals if track.name == bar]
        for track in (own, *near, *viewer.intervals):
            bounds = None if track is None else track.interval_at(viewer.time)
            if bounds is not None and bounds[0] < bounds[1]:
                view = viewer.views[track.name]
                if viewer._in_sight(view):
                    viewer._select(view, track.position_at(bounds[0]))
                return bounds
        return None
