"""Per-figure palettes shared by fastplotlib and ImGui."""

import re
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Palette:
    surface: str
    raised: str  # menus, tooltips and the key list
    hover: str  # the menu row under the pointer
    divider: str
    rail: str  # the scrub strip
    text: str
    bright: str  # the name of the view under the pointer, and scale bars
    muted: str
    accent: str  # the cursor and any state that differs from the default
    error: str
    trace: str  # one trace
    comparisons: tuple  # additional lines on the same scale
    stack: str  # stacked traces
    events: tuple  # one color per row, repeated down the rows
    interval: str
    bands: tuple  # further interval sets
    interval_active: str
    interval_label: str


PALETTES = {
    "dark": Palette(
        surface="#0c0f12",
        raised="#161a20",
        hover="#20252d",
        divider="#1b2027",
        rail="#2c323b",
        text="#c4cad3",
        bright="#e6e9ee",
        muted="#6c7582",
        accent="#f0b24a",
        error="#ff9898",
        trace="#ababff",
        comparisons=("#56ddbf", "#ff928a", "#82c8ff", "#eab2fa", "#c5e98e"),
        stack="#ffffff",
        events=(
            "#87ceeb",
            "#6495ed",
            "#4169e1",
            "#2b4bff",
            "#ff00ff",
            "#ff1493",
            "#dc143c",
            "#ff0000",
            "#ff4500",
            "#ff6347",
            "#ff8c00",
            "#ffa500",
            "#ffd700",
            "#9acd32",
            "#32cd32",
            "#3cb371",
            "#7fffd4",
            "#add8e6",
        ),
        interval="#324e7b",
        bands=("#225e52", "#703f55", "#554472", "#685139"),
        interval_active="#4a70ad",
        interval_label="#deedff",
    ),
    "light": Palette(
        surface="#fbfbfc",
        raised="#f1f3f6",
        hover="#e2e6ec",
        divider="#dde1e7",
        rail="#c3cad3",
        text="#3a4350",
        bright="#12181f",
        muted="#7a8492",
        accent="#b86e00",
        error="#b12234",
        trace="#5b4fd6",
        comparisons=("#007e69", "#bd3537", "#00689c", "#ae3982", "#5b7614"),
        stack="#1f2835",
        events=(
            "#2a8fbd",
            "#3f6fd6",
            "#2f4fc4",
            "#1a1fd0",
            "#c010c0",
            "#d6117a",
            "#c01236",
            "#d81414",
            "#d93d00",
            "#d9482f",
            "#cf7000",
            "#b87a00",
            "#9a8500",
            "#6f9a1a",
            "#249a24",
            "#2a8f57",
            "#1f9c82",
            "#4a8fa8",
        ),
        interval="#cfe0f5",
        bands=("#bee9de", "#f8d2df", "#e5d6f6", "#f6e2c6"),
        interval_active="#a5c9f3",
        interval_label="#163960",
    ),
}


def palette(name):
    if name not in PALETTES:
        raise ValueError("theme must be 'dark' or 'light'")
    return PALETTES[name]


def check_color(color):
    """None restores the placement's theme color."""
    if color is not None and not (
        isinstance(color, str) and re.fullmatch("#[0-9a-fA-F]{6}", color)
    ):
        raise ValueError("Layer color must be '#rrggbb' or None")


def _decoded_alike(value):
    """The byte that a plain 2.2 power decodes to what sRGB makes of this one."""
    c = value / 255
    linear = c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4
    return round(255 * linear ** (1 / 2.2))


# wgpu's ImGui backend decodes colors with a 2.2 power, which would crush a dark
# surface next to the same color drawn by pygfx.
_IMGUI = bytes(map(_decoded_alike, range(256)))


def u32(color, alpha=1.0):
    """Pack "#rrggbb" as the 0xAABBGGRR integer that ImGui draw lists take."""
    red, green, blue = bytes.fromhex(color[1:]).translate(_IMGUI)
    return round(255 * alpha) << 24 | blue << 16 | green << 8 | red


def rgba(colors):
    """Rows of float32 RGBA for a vertex color buffer."""
    table = np.ones((len(colors), 4), dtype=np.float32)
    table[:, :3] = [list(bytes.fromhex(color[1:])) for color in colors]
    table[:, :3] /= 255
    return table


def mesh_colors(colors):
    """Mesh vertex buffers expect linear RGB, unlike uniform hex colors."""
    table = rgba(colors)
    rgb = table[:, :3]
    rgb[:] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return table


class RowColors:
    """Map source rows to a stable category, a linear range or a repeating phase."""

    def __init__(self, field, values, mode, limits):
        self.field = field
        self.mode = mode
        self.limits = None
        self.gradient = ()
        if mode == "categorical":
            if limits is not None:
                raise ValueError("Categorical colors do not use limits")
            self.indices = values
            return
        if mode not in ("linear", "cyclic"):
            raise ValueError("Choose categorical, linear or cyclic colors")
        valid = np.isfinite(values)
        if limits is None:
            if valid.any():
                low, high = values[valid].min(), values[valid].max()
                limits = (low, high) if low < high else (low - 0.5, high + 0.5)
            else:
                limits = 0.0, 1.0
        low, high = limits
        if not (np.isfinite(low) and np.isfinite(high) and low < high):
            raise ValueError("Color limits must be finite and increasing")
        self.limits = low, high
        fraction = (values[valid] - low) / (high - low)
        fraction = fraction % 1 if mode == "cyclic" else fraction.clip(0, 1)
        self.indices = np.full(len(values), -1, dtype=int)
        self.indices[valid] = np.rint(255 * fraction).astype(int)

        from fastplotlib.utils import get_cmap

        self.ramp = get_cmap("cmocean:phase" if mode == "cyclic" else "viridis")
        stops = self.ramp[np.linspace(0, 255, 12, dtype=int), :3]
        self.gradient = [
            "#" + bytes(row).hex() for row in np.rint(255 * stops).astype(np.uint8)
        ]

    def table(self, colors):
        palette = rgba(colors.events) if self.mode == "categorical" else self.ramp
        table = palette[self.indices % len(palette)]
        table[self.indices < 0] = rgba([colors.muted])[0]
        return table
