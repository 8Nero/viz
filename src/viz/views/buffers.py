"""Reuse fastplotlib vertex, color and mesh buffers across frames in every kind of view."""

import numpy as np


def capacity_for(count):
    """A power of two with room for so many, so that buffers seldom have to grow."""
    return 1 << (count - 1).bit_length()


def upload(graphic, xy):
    """Grow the vertex buffer only when needed and draw just the live prefix.

    Without a third column the vertices keep the depth of zero that they start with.
    """
    count = len(xy)
    graphic.visible = count > 0
    if count > graphic.data.buffer.nitems:
        graphic.data = np.zeros((capacity_for(count), 3), dtype=np.float32)
    if count:
        graphic.data[:count, : np.shape(xy)[1]] = xy
    graphic.data.buffer.draw_range = 0, count


def tint(graphic, colors):
    """Give a graphic one hex color, or each live vertex its own. The color buffer stays."""
    single = isinstance(colors, str)
    buffer = getattr(graphic.colors, "buffer", None)
    capacity = graphic.data.buffer.nitems
    # One color needs no buffer, but if there is one it has to fit the vertices.
    fits = single if buffer is None else buffer.nitems == capacity
    if not fits:
        graphic.colors = np.zeros((capacity, 4), dtype=np.float32)
    if single:
        graphic.colors = colors
    else:
        buffer = graphic.colors.buffer
        buffer.data[: len(colors)] = colors
        buffer.update_range(0, len(colors))


def shade(graphic, cmap, places, endless=False):
    """Color a line by the place of each live vertex on a map, and by the map in between.

    An endless map starts over where a place goes on beyond 1.
    """
    now, new = graphic.cmap, cmap.smooth
    # Two maps with different numbers of colors cannot even be compared.
    if now is None or len(now.color_stops) != len(new.color_stops) or now != new:
        graphic.cmap = new
    texture = graphic.world_object.material.map
    texture.wrap_s = "repeat" if endless else "clamp"
    texture.mag_filter = texture.min_filter = "nearest"  # so that the ends never mix
    everywhere = np.zeros(graphic.data.buffer.nitems, dtype=np.float32)
    everywhere[: len(places)] = np.nan_to_num(places)
    graphic.cmap_transform = everywhere
    graphic.cmap_range = 0, 1


def draw_quads(subplot, graphic, corners, table):
    """One mesh with a quad per four corners and color, including in Figure exports."""
    count = len(corners)
    if not count:
        if graphic is not None:
            graphic.visible = False
        return graphic
    if graphic is None or count > graphic.indices.buffer.nitems:
        from fastplotlib.graphics import MeshGraphic

        if graphic is not None:
            subplot.delete_graphic(graphic)
        capacity = capacity_for(count)
        vertices = np.zeros((4 * capacity, 3), dtype=np.float32)
        quads = np.arange(4 * capacity, dtype=np.int32).reshape(-1, 4)
        colors = np.ones((4 * capacity, 4), dtype=np.float32)
        # Basic bands need no lights. add_mesh installs two persistent lights
        # each time a mesh is replaced. Insert behind the data without recentering.
        graphic = MeshGraphic(vertices, quads, mode="basic", colors=colors)
        subplot.insert_graphic(graphic, center=False)
        graphic.world_object.render_order = -1
        graphic.world_object.material.depth_write = False
    graphic.positions.buffer.data[: 4 * count, :2] = corners.reshape(-1, 2)
    graphic.positions.buffer.update_range(0, 4 * count)
    graphic.colors.buffer.data[: 4 * count].reshape(count, 4, 4)[:] = table[:, None]
    graphic.colors.buffer.update_range(0, 4 * count)
    graphic.indices.buffer.draw_range = 0, count
    graphic.visible = True
    return graphic
