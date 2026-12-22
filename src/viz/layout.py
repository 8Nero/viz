"""Geometry and display order of time plots and the shared spatial row."""

from itertools import pairwise


def _height(panel):
    """A row of intervals or one event train starts slim."""
    if panel.track.kind == "intervals":
        # Splitting categories never resizes neighboring plots.
        return 0.3 * len(panel.interval_layers)
    if panel.track.kind == "events" and len(panel.track.labels) == 1:
        return 0.5
    return 1.0


def _spans(weights, ratios):
    """Allocate fractional lengths. The final edge must be exactly one."""
    sizes = {item: weight * ratios.get(item, 1) for item, weight in weights.items()}
    total = sum(sizes.values())
    start = 0
    for i, (item, size) in enumerate(sizes.items()):
        end = 1 if i == len(sizes) - 1 else start + size / total
        yield item, start, end
        start = end


class Layout:
    """Manage relative sizes and order without changing any layer or clock."""

    def __init__(self, views):
        self.order = list(views)
        self.ratios = {}, {}  # width and height multipliers follow their view
        self.spatial_below = False
        self.maximized = None

    @property
    def visible_count(self):
        return len(self.time_panels) + len(self.tiles)

    def arrange(self):
        """Keep time plots full width and cameras and trajectories in a single row."""
        from .views import Panel

        self.tiles, self.time_panels, self.spatial_panels = [], [], []
        for view in self.order:
            visible = view.shown and self.maximized in (None, view)
            if visible != view.visible:
                view.set_visible(visible)
            if not visible:
                continue
            if isinstance(view, Panel):
                if view.state is None:
                    self.time_panels.append(view)
                    continue
                self.spatial_panels.append(view)
            self.tiles.append(view)

        heights = {panel: _height(panel) for panel in self.time_panels}
        if self.tiles:
            # None denotes the entire spatial row, above or below the time plots.
            share = 0.46 if len(heights) > 1 else 0.56
            spatial = {None: sum(heights.values()) * share / (1 - share) or 1}
            heights = heights | spatial if self.spatial_below else spatial | heights
        self.dividers = {}
        for panel, y, bottom in self._split(1, heights):
            if panel is not None:
                frame = panel.subplot.frame
                frame.spacing["sides"] = 0
                frame.rect = (0, y, 1, bottom - y)
                continue
            self.tile_bounds = y, bottom
            for tile, x, right in self._split(0, dict.fromkeys(self.tiles, 1)):
                frame = tile.subplot.frame
                frame.spacing["sides"] = int(tile is not self.tiles[-1])
                frame.rect = (x, y, right - x, bottom - y)

    def _split(self, axis, weights):
        spans = list(_spans(weights, self.ratios[axis]))
        for (a, start, pos), (b, _, end) in pairwise(spans):
            self.dividers[axis, a, b] = start, pos, end
        return spans

    def resize(self, divider, bounds, ratios, delta):
        """Scale just the adjacent pair relative to the start of a drag."""
        axis, a, b = divider
        start, pos, end = bounds
        sizes = self.ratios[axis]
        sizes[a] = ratios.get(a, 1) * (1 + delta / (pos - start))
        sizes[b] = ratios.get(b, 1) * (1 - delta / (end - pos))
        self.arrange()

    def move(self, view, index):
        """Insert at a visible group index, leaving hidden and other views in place."""
        group = self.tiles if view in self.tiles else self.time_panels
        if group.index(view) == index:
            return False
        ordered = group.copy()
        ordered.remove(view)
        ordered.insert(index, view)
        replacements = dict(zip(group, ordered))
        self.order = [replacements.get(item, item) for item in self.order]
        return True

    def flip_spatial_row(self):
        """Move the entire spatial row without changing the order of its views."""
        self.spatial_below = not self.spatial_below
        self.arrange()
