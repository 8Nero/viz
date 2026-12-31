"""Per-figure palettes shared by fastplotlib and ImGui."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Palette:
    surface: str
    raised: str  # menus, tooltips and Find
    hover: str  # the menu row under the pointer
    divider: str
    rail: str  # the line of a row of the session, frames of plates, a path outside of its box
    text: str
    bright: str  # the cursor, the name of the view under the pointer, and scale bars
    path: str  # the whole path behind its trail
    muted: str  # quiet marks
    hint: str  # quiet words, readable on every menu surface
    accent: str  # only the time of the cursor and the current point of a path
    on_accent: str  # words and edges on the accent
    contact: str  # a probe contact without a row to take its color from
    error: str
    trace: str  # one trace
    comparisons: tuple  # additional lines on the same scale
    stack: str  # stacked traces, and the neutral color to pick
    event: str  # ticks
    labels: tuple  # the map "viz", for a few labels and for whole interval sets
    probes: tuple  # traces and events of each probe, the same as in pipeline
    shanks: tuple  # for each probe the maps "probe1" to "probe4", a shade per shank
    more: str  # the map for more labels than that
    fill: float  # share of a band's color that is left behind the data
    tint: float  # opacity of intervals behind the data of other views, in linear light
    glow: float  # share of its color that a selected interval has there


PALETTES = {
    "dark": Palette(
        surface="#0d0d0d",
        raised="#1a1a1a",
        hover="#333333",
        divider="#262626",
        rail="#454545",
        text="#cccccc",
        bright="#f0f0f0",
        path="#383838",
        muted="#7c7c7c",
        hint="#a3a3a3",
        accent="#fee35b",
        on_accent="#171717",
        contact="#7c7c7c",
        error="#ff8f86",
        trace="#cccccc",
        comparisons=("#56ddbf", "#ff928a", "#82c8ff", "#eab2fa", "#c5e98e"),
        stack="#a0a0a0",
        event="#cccccc",
        labels=("#399491", "#b96546", "#8d73d0", "#97a755", "#6bb0d7"),
        probes=("#6d95ee", "#c98f34", "#49c4aa", "#c678cb"),
        shanks=(
            ("#585edd", "#6789f2", "#80b3fd", "#9fdaff"),
            ("#a15f16", "#b9854a", "#d0a97d", "#ecccac"),
            ("#008977", "#2ea78b", "#7dc2a3", "#b6dfbd"),
            ("#ae3d99", "#c16bbf", "#cf9ae0", "#dfc5ff"),
        ),
        more="ibm:ibm_dark",
        fill=0.36,
        tint=0.0034,
        glow=0.14,
    ),
    "light": Palette(
        surface="#ffffff",
        raised="#f4f4f4",
        hover="#e2e2e2",
        divider="#dcdcdc",
        rail="#c4c4c4",
        text="#3d3d3d",
        bright="#171717",
        path="#d4d4d4",
        muted="#787878",
        hint="#5e5e5e",
        accent="#fee35b",
        on_accent="#171717",
        contact="#939393",
        error="#b3201c",
        trace="#3d3d3d",
        comparisons=("#007e69", "#bd3537", "#00689c", "#ae3982", "#5b7614"),
        stack="#5a5a5a",
        event="#3d3d3d",
        labels=("#2196a2", "#c86149", "#7e68cd", "#5f5f06", "#2e6992"),
        probes=("#1f4fd8", "#a56800", "#08856a", "#a955af"),
        shanks=(
            ("#2c2693", "#2c46be", "#3370c7", "#4696d3"),
            ("#622c00", "#804700", "#94672e", "#ae875d"),
            ("#004f42", "#006d51", "#238461", "#699e74"),
            ("#6b005c", "#882088", "#9353a7", "#9e7dc8"),
        ),
        more="ibm:ibm_light",
        fill=0.26,
        tint=0.072,
        glow=0.13,
    ),
}


def palette(name):
    if name not in PALETTES:
        raise ValueError("theme must be 'dark' or 'light'")
    return PALETTES[name]


def linear_rgb(rgb):
    """Decode sRGB components in the range 0 to 1."""
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


# wgpu's ImGui backend decodes colors with a 2.2 power, which would crush a dark
# surface next to the same color drawn by pygfx.
_IMGUI = np.rint(255 * linear_rgb(np.arange(256) / 255) ** (1 / 2.2)).astype(np.uint8).tobytes()


def u32(color, alpha=1.0):
    """Pack a hex color or a row from an RGBA table for ImGui draw lists."""
    if isinstance(color, str):
        rgb = bytes.fromhex(color[1:])
    else:
        rgb = np.rint(color[:3] * 255).astype(np.uint8).tobytes()
    red, green, blue = rgb.translate(_IMGUI)
    return round(255 * alpha) << 24 | blue << 16 | green << 8 | red


def pack(table):
    """The same for every row of an RGBA table, as a list."""
    lut = np.frombuffer(_IMGUI, np.uint8)
    red, green, blue = lut[np.rint(table[:, :3] * 255).astype(np.uint8)].astype(np.uint32).T
    return (0xFF000000 | blue << 16 | green << 8 | red).tolist()


def rgba(colors):
    """Rows of float32 RGBA for a vertex color buffer."""
    table = np.ones((len(colors), 4), dtype=np.float32)
    table[:, :3] = [list(bytes.fromhex(color[1:])) for color in colors]
    table[:, :3] /= 255
    return table


def mesh_colors(table):
    """Mesh vertex buffers expect linear RGB, unlike every other color here."""
    linear = table.copy()
    linear[:, :3] = linear_rgb(table[:, :3])
    return linear


def _row(color):
    """A hex color as RGBA. One that is a row of a table already stays the same."""
    return rgba([color])[0] if isinstance(color, str) else color


def mix(color, other, share):
    """This share of another color in one, as opaque RGBA. It mixes numbers, unlike ImGui."""
    return (1 - share) * _row(color) + share * _row(other)


def blend(table, palette, share):
    """Colors as they look over the background at this opacity."""
    mixed = table.copy()
    mixed[:, :3] = share * table[:, :3] + (1 - share) * rgba([palette.surface])[:, :3]
    return mixed


def veil(palette, share):
    """The bright color for ImGui, so that this share of it lies over the background.

    ImGui mixes light and not numbers, in which the same share is far stronger on a dark one.
    """
    return u32(palette.bright, light_share(palette, palette.bright, share))


def light_share(palette, color, share):
    """The opacity in linear light at which this share of a color seems to lie on the background."""
    colors = palette.surface, color, mix(palette.surface, color, share)
    ground, full, seen = (float(linear_rgb(_row(c)[:3]).sum()) for c in colors)
    if abs(full - ground) < 1e-6:
        return share  # as light as the background, so any opacity looks alike
    return min(1.0, max(0.0, (seen - ground) / (full - ground)))
