"""Per-figure palettes shared by fastplotlib and ImGui."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Palette:
    surface: str
    raised: str  # menus, tooltips and Find
    hover: str  # the menu row under the pointer
    divider: str
    rail: str  # the line of a row of the session, and frames of plates
    text: str
    bright: str  # the name of the view under the pointer, and scale bars
    path: str  # the whole path behind its trail
    muted: str  # quiet marks
    hint: str  # quiet words, readable on every menu surface
    accent: str  # the cursor and the rows of the contact under the pointer
    on_accent: str  # words on a plate in the accent
    contact: str  # a probe contact without a row to take its color from
    error: str
    trace: str  # one trace
    comparisons: tuple  # additional lines on the same scale
    stack: str  # stacked traces, and the neutral color to pick
    event: str  # ticks
    labels: tuple  # the map "viz", for a few labels and for whole interval sets
    more: str  # the map for more labels than that
    fill: float  # share of a band's color that is left behind the data
    tint: float  # opacity of intervals behind the data of other views, in linear light


PALETTES = {
    "dark": Palette(
        surface="#0c0f12",
        raised="#161a20",
        hover="#20252d",
        divider="#1b2027",
        rail="#2c323b",
        text="#c4cad3",
        bright="#ffffff",
        path="#333b46",
        muted="#6c7582",
        hint="#8a94a3",
        accent="#f0b24a",
        on_accent="#1a1305",
        contact="#6c7582",
        error="#ff9898",
        trace="#ababff",
        comparisons=("#56ddbf", "#ff928a", "#82c8ff", "#eab2fa", "#c5e98e"),
        stack="#a3acbb",
        event="#87ceeb",
        labels=("#3f9e88", "#c86f4f", "#8b79d1", "#b08a3c", "#4f86c6"),
        more="ibm:ibm_dark",
        fill=0.36,
        tint=0.0034,
    ),
    "light": Palette(
        surface="#fbfbfc",
        raised="#f1f3f6",
        hover="#e2e6ec",
        divider="#dde1e7",
        rail="#c3cad3",
        text="#3a4350",
        bright="#12181f",
        path="#d5dae1",
        muted="#7a8492",
        hint="#5c6572",
        accent="#b86e00",
        on_accent="#ffffff",
        contact="#c3cad3",
        error="#b12234",
        trace="#5b4fd6",
        comparisons=("#007e69", "#bd3537", "#00689c", "#ae3982", "#5b7614"),
        stack="#66707f",
        event="#2a8fbd",
        labels=("#1f8a74", "#c25a3a", "#7561c4", "#9a7420", "#3a76bd"),
        more="ibm:ibm_light",
        fill=0.26,
        tint=0.072,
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
    colors = palette.surface, palette.bright, mix(palette.surface, palette.bright, share)
    ground, bright, seen = (linear_rgb(_row(color)[:3]).sum() for color in colors)
    return u32(palette.bright, float((seen - ground) / (bright - ground)))
