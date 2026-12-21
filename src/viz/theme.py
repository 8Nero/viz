"""Per-figure palettes shared by fastplotlib and ImGui."""

import re
from dataclasses import dataclass
from functools import lru_cache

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
    muted: str  # quiet marks
    hint: str  # quiet words, readable on every menu surface
    accent: str  # the cursor and any state that differs from the default
    accent_text: str  # the same state written in small text
    contact: str  # a probe contact that is not selected
    layer_drop: str  # distinguish an overlay from an amber layout insertion
    error: str
    veil: float  # opacity over the other rows while one is inspected
    trace: str  # one trace
    comparisons: tuple  # additional lines on the same scale
    stack: str  # stacked traces
    events: tuple  # one color per row, repeated down the rows
    interval: str
    bands: tuple  # further interval sets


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
        hint="#8a94a3",
        accent="#f0b24a",
        accent_text="#f0b24a",
        contact="#6c7582",
        layer_drop="#56ddbf",
        error="#ff9898",
        veil=0.70,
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
        hint="#5c6572",
        accent="#b86e00",
        accent_text="#955900",
        contact="#c3cad3",
        layer_drop="#007e69",
        error="#b12234",
        veil=0.14,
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
    """Pack a hex color or a row from an RGBA table for ImGui draw lists."""
    if isinstance(color, str):
        rgb = bytes.fromhex(color[1:])
    else:
        rgb = np.rint(color[:3] * 255).astype(np.uint8).tobytes()
    red, green, blue = rgb.translate(_IMGUI)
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


CATEGORIES = ("viz", "tab10", "Set2", "Dark2")
CYCLIC = ("phase", "twilight", "twilight_shifted")
UNIFORM = ("viridis", "plasma", "inferno", "magma", "cividis")
SEQUENTIAL = ("Greys", "Purples", "Blues", "Greens", "Oranges", "Reds")
ROW_MAPS = {
    "categorical": CATEGORIES,
    "cyclic": CYCLIC,
    "linear": UNIFORM + SEQUENTIAL,
}


def row_palette(mode, palette):
    """A colormap implies its mapping. Legacy mode-only calls use the first palette."""
    if palette is None:
        if mode is None:
            mode = "categorical"
        if mode not in ROW_MAPS:
            raise ValueError("Choose categorical, linear or cyclic colors")
        return ROW_MAPS[mode][0]
    actual = row_mode(palette)
    if mode is not None and mode != actual:
        raise ValueError(f"{palette!r} requires {actual} colors")
    return palette


def row_mode(palette):
    for mode, names in ROW_MAPS.items():
        if palette in names:
            return mode
    raise ValueError(f"Unknown row colormap {palette!r}")


@lru_cache(maxsize=24)
def _ramp(name):
    from fastplotlib.utils import get_cmap

    aliases = {"phase": "cmocean:phase", "coolwarm": "matplotlib:coolwarm"}
    return get_cmap(aliases.get(name, name))


@lru_cache(maxsize=48)
def preview(name, count=32):
    """Sample the same table as the plot, once per colormap and swatch size."""
    ramp = _ramp(name)
    stops = ramp[np.linspace(0, len(ramp) - 1, min(len(ramp), count), dtype=int), :3]
    return tuple("#" + bytes(row).hex() for row in np.rint(255 * stops).astype(np.uint8))


def _color_limits(limits):
    low, high = map(float, limits)
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError("Color limits must be finite and increasing")
    return low, high


class HeatmapColors:
    """One stable value scale for all channels. Alpha zero is reserved for missing data."""

    palettes = ("auto", "viridis", "inferno", "coolwarm")

    def __init__(self, palette="auto", limits=None):
        self.manual_limits = _color_limits(limits) if limits is not None else None
        self.limits = self.manual_limits
        self.gradient = ()
        self.set_palette(palette)

    def set_palette(self, palette):
        """Recolor the current range while preserving automatic or manual fitting."""
        if palette not in self.palettes:
            raise ValueError(f"Choose an image palette from {self.palettes}")
        self.palette = palette
        if self.limits is not None:
            self._set_range(*self.limits)

    @property
    def automatic(self):
        signed = self.limits and self.limits[0] < 0 < self.limits[1]
        return "coolwarm" if signed else "viridis"

    def _set_range(self, low, high):
        self.limits = low, high
        name = self.automatic if self.palette == "auto" else self.palette
        self.gradient = preview(name, 12)
        self.ramp = np.zeros((257, 4), dtype=np.uint8)
        self.ramp[:256] = np.rint(255 * _ramp(name))

    def fit(self, limits):
        if self.limits is not None or limits is None:
            return
        low, high = limits
        if low < 0 < high:
            high = max(-low, high)
            low = -high
        elif low == high:
            low, high = (low, 0) if low < 0 else (0, high or 1)
        self._set_range(low, high)

    def fraction(self, value):
        low, high = self.limits
        if self.palette in ("auto", "coolwarm") and low < 0 < high and -low != high:
            # Asymmetric manual endpoints still put zero at the neutral color.
            return np.clip(0.5 + 0.5 * value / np.where(value < 0, -low, high), 0, 1)
        return np.clip((value - low) / (high - low), 0, 1)

    def image(self, data, order):
        # Resample palette indices before expanding them to four color channels.
        # The extra entry is transparent, independently of the color for zero.
        fraction = self.fraction(data.values)
        fraction[~data.valid] = 0
        indices = np.rint(255 * fraction).astype(np.uint16)
        indices[~data.valid] = 256
        if data.pixels is not None:
            indices = indices[data.pixels]
            indices[data.pixels < 0] = 256
        return np.take(self.ramp, indices.T[order], axis=0)


class IntervalColors:
    """Follow the category, or index a second field or duration by source position."""

    def __init__(self, palette=None, *, categories=None, durations=None):
        self.categories = categories
        self.limits = None
        self.indices = None
        if durations is None:
            self.palette = palette or "Set2"
            if self.palette not in CATEGORIES:
                raise ValueError("Interval categories need a categorical colormap")
            if categories is not None:
                self.indices = categories.codes
        else:
            self.palette = palette or "viridis"
            if self.palette not in UNIFORM:
                raise ValueError("Choose a continuous colormap for duration")
            if len(durations):
                low, high = self.limits = durations.min(), durations.max()
                fraction = (durations - low) / (high - low or 1)
            else:
                self.limits = (0.0, 0.0)
                fraction = durations
            self.indices = np.rint((len(preview(self.palette)) - 1) * fraction).astype(int)

    def swatches(self, colors):
        return colors.events if self.palette == "viz" else preview(self.palette)

    def fills(self, colors, *, strip):
        """Keep the exact palette on strips, with quieter fills behind labels."""
        table = mesh_colors(self.swatches(colors))
        if not strip:
            if colors is PALETTES["dark"]:
                table[:, :3] *= 0.2
            else:
                table[:, :3] = 0.32 * table[:, :3] + 0.68
        return table

    def painted(self, colors, *, strip):
        """The fills as hex colors, for a legend beside the bands."""
        rgb = self.fills(colors, strip=strip)[:, :3]
        rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
        return ["#" + bytes(row).hex() for row in np.rint(255 * rgb).astype(np.uint8)]


class RowColors:
    """Map source rows to a stable category, a linear range or a repeating phase."""

    def __init__(self, field, values, palette, limits):
        self.field = field
        self.palette = palette
        self.mode = mode = row_mode(palette)
        self.fixed = limits is not None
        self.limits = None
        self.gradient = ()
        if mode == "categorical":
            if limits is not None:
                raise ValueError("Categorical colors do not use limits")
            self.indices = values
            return
        valid = np.isfinite(values)
        if limits is None:
            if valid.any():
                low, high = values[valid].min(), values[valid].max()
                limits = (low, high) if low < high else (low - 0.5, high + 0.5)
            else:
                limits = 0.0, 1.0
        low, high = self.limits = _color_limits(limits)
        fraction = (values[valid] - low) / (high - low)
        fraction = fraction % 1 if mode == "cyclic" else fraction.clip(0, 1)
        self.indices = np.full(len(values), -1, dtype=int)
        self.indices[valid] = np.rint((len(_ramp(palette)) - 1) * fraction).astype(int)
        self.gradient = preview(palette, 12)

    def table(self, colors):
        palette = rgba(colors.events) if self.palette == "viz" else _ramp(self.palette)
        table = palette[self.indices % len(palette)]
        table[self.indices < 0] = rgba([colors.muted])[0]
        return table
