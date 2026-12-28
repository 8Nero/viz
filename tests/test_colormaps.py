"""Names, colors and choices of color maps, compared with what cmap itself reads."""

import re
from dataclasses import replace
from functools import cache

import cmap
import numpy as np
import pytest

from viz.style import colormaps
from viz.style.colormaps import automatic, catalog, choices, colormap, hex_color
from viz.style.theme import PALETTES, rgba

# Whoever only names a color or a map should not read a warning about it.
pytestmark = pytest.mark.filterwarnings("error")
DARK, LIGHT = PALETTES["dark"], PALETTES["light"]


@pytest.fixture
def unread(monkeypatch):
    """Start with no map read. cmap warns about a name only when it reads it the first time."""
    fresh = cmap.Catalog()
    monkeypatch.setattr(cmap.Colormap, "catalog", staticmethod(lambda: fresh))
    for name in ("_maps", "catalog"):
        monkeypatch.setattr(colormaps, name, cache(getattr(colormaps, name).__wrapped__))


def full_names():
    return cmap.Colormap.catalog().unique_keys(prefer_short_names=False, normalized_names=True)


def family(name):
    """The name without a number of colors, as in accent_3 to accent_8."""
    return re.sub(r"_\d+$", "", name)


def contrast(table, surface):
    rgb = np.vstack([table, rgba([surface])])[:, :3].astype(float)
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    light = linear @ [0.2126, 0.7152, 0.0722] + 0.05
    return np.maximum(light[:-1], light[-1]) / np.minimum(light[:-1], light[-1])


@pytest.mark.parametrize(
    "key, source, kind, spellings",
    [
        ("viridis", "bids", "sequential", ["VIRIDIS", "BIDS:Viridis", "matplotlib:viridis"]),
        ("matplotlib:coolwarm", "matplotlib", "diverging", ["Matplotlib:CoolWarm", "coolwarm"]),
        ("colorbrewer:rdbu", "colorbrewer", "diverging", ["RdBu"]),
        ("cmocean:ice", "cmocean", "sequential", ["ice"]),
        ("cet_c6", "colorcet", "cyclic", ["CET-C6", "cet c6", "colorcet:cet_c6"]),
        ("tab10", "tableau", "labels", ["Tab10", "tableau:tab10"]),
        ("turbo", "google", "other", ["Turbo", "google:turbo"]),
        ("viz", "viz", "labels", ["Viz"]),
    ],
)
def test_every_spelling_of_a_name_gives_the_same_map(key, source, kind, spellings):
    m = colormap(key, DARK)
    name = key.rpartition(":")[2]
    assert (m.key, m.name, m.source, m.kind) == (key, name, source, kind)
    back = m.reversed
    assert (back.key, back.name) == (f"{key}_r", f"{name}_r") and back.reversed is m
    np.testing.assert_array_equal(back.table, m.table[::-1])
    for spelling in (key, *spellings):
        assert colormap(spelling, DARK) is m
        assert colormap(f"{spelling}_R", DARK) is back
        assert colormap(f"{spelling}_r_r", DARK) is m


def test_the_map_of_viz_follows_the_palette():
    for p in PALETTES.values():
        np.testing.assert_array_equal(colormap("viz", p).colors, rgba(p.labels))
        np.testing.assert_array_equal(colormap("probe2", p).colors, rgba(p.shanks[1]))
        assert colormap("viz", replace(p, text="#123456")) is colormap("viz", p)
    assert colormap("viridis", LIGHT) is colormap("viridis", DARK)


def test_a_name_of_several_maps_is_read_without_a_warning(unread, caplog, capfd):
    names = [name.partition(":")[2] for name in full_names()]
    shared = {name for name in names if names.count(name) > 1}
    assert "coolwarm" in shared
    for name in shared:
        assert colormap(name, DARK).name == name and len(colormap(name, DARK).table)
    assert not caplog.records and capfd.readouterr() == ("", "")
    cmap.Colormap("coolwarm")
    assert "also available as" in caplog.text


def test_a_key_names_the_same_map_here_and_in_cmap(unread, caplog):
    maps = colormaps.catalog()
    for m in (*maps, *(m.reversed for m in maps)):
        assert colormap(m.key, DARK) is m is colormap(f"{m.source}:{m.name}", DARK)
        assert cmap.Colormap(m.key).name.lower() == f"{m.source}:{m.name}"
    assert not caplog.records


@pytest.mark.parametrize(
    "name, question",
    [
        ("virdis", r" Did you mean viridis\?"),
        ("Virdis_r", r" Did you mean viridis_r\?"),
        ("crameri:viridis", r" Did you mean viridis\?"),
        ("CET-L33", r" Did you mean cet_l3 or .*\?"),
        ("batlo", r" Did you mean batlow( or batlow\w){2}\?"),
        ("vizz", r" Did you mean viz\?"),
        ("nothing like it", ""),
    ],
)
def test_an_unknown_name_is_answered_with_similar_ones(name, question):
    with pytest.raises(ValueError) as error:
        colormap(name, DARK)
    assert re.fullmatch(rf"Unknown color map '{name}'\.{question}", str(error.value))


def test_smooth_maps_have_the_steps_that_fastplotlib_draws():
    compared = 0
    for name in full_names():
        m, theirs = colormap(name, DARK), cmap.Colormap(name)
        assert m.table.dtype == np.float32 and m.table.shape[1] == 4
        assert (m.colors is None) == (theirs.interpolation == "linear")
        if m.colors is not None:
            assert m.table is m.colors and len(m.colors) == len(theirs.color_stops)
            continue
        assert len(m.table) == 256
        table = theirs.lut(256)
        table[:, 3] = 1  # opacity has its own setting
        if len(table) == 256:  # cmap returns all 257 colors of a map that has so many
            np.testing.assert_allclose(m.table, table, atol=1e-6)
            compared += 1
    assert compared > 100


def test_a_list_gives_single_colors_and_a_gradient_through_them():
    m = colormap(["red", (0, 255, 0), "#00F"], DARK)
    assert (m.key, m.source, m.kind) == (None, "", "other")
    red, green, blue = rgba(["#ff0000", "#00ff00", "#0000ff"])
    np.testing.assert_array_equal(m.each(4), [red, green, blue, red])
    np.testing.assert_array_equal(m.reversed.each(1), [blue])
    middle = (red + green) / 2
    np.testing.assert_allclose(m.at([0, 0.25, 0.5, 1]), [red, middle, green, blue], atol=0.01)
    assert colormap(m, LIGHT) is m
    again = colormap(np.array([red, green, blue]), LIGHT)
    np.testing.assert_array_equal(again.table, m.table)
    np.testing.assert_array_equal(colormap(["red"], DARK).at([0, 1]), [red, red])


def test_a_dict_puts_colors_at_their_positions():
    m = colormap({1: "white", 0: "black", 0.2: "red"}, DARK)
    assert m.key is None and m.colors is None and len(m.table) == 256
    np.testing.assert_allclose(
        m.at([0, 0.1, 0.2, 0.6, 1])[:, :3],
        [[0, 0, 0], [0.5, 0, 0], [1, 0, 0], [1, 0.5, 0.5], [1, 1, 1]],
        atol=0.01,
    )


def test_a_cmap_object_is_recognized_by_its_colors_and_not_by_its_name_alone():
    for name in ("viridis", "colorbrewer:rdbu_r", "tab10"):
        assert colormap(cmap.Colormap(name), DARK) is colormap(name, DARK)
    other = colormap(cmap.Colormap(["red", "blue"], name="viridis"), DARK)
    assert (other.key, other.source) == (None, "")
    np.testing.assert_array_equal(other.table[[0, -1]], rgba(["#ff0000", "#0000ff"]))
    shifted = colormap(cmap.Colormap("phase").shifted(0.25), DARK)
    assert shifted.key is None and shifted.kind == "cyclic"
    strong = colormap(cmap.Colormap(["hsl(20, 150%, 90%)", "red"]), DARK)  # 1.05 red
    assert strong.table.min() >= 0 and strong.table.max() <= 1
    labels = colormap(cmap.Colormap(["red", "blue"], category="qualitative"), DARK)
    assert labels.kind == "labels" and len(labels.colors) == 2


@pytest.mark.parametrize(
    "value, message",
    [
        (3, "Unknown color map 3. Use a name such as 'viridis', a list"),
        ([], "at least one color"),
        ({}, "at least one color"),
        (["red", "rod"], "Unknown color 'rod'"),
        (["red", "#ff000080"], "'#ff000080' is transparent"),
        ({0: "red", 255: "blue"}, "from 0 to 1"),
        ({"red": 0, "blue": 1}, "from 0 to 1"),
    ],
)
def test_an_error_says_which_part_of_a_map_is_wrong(value, message):
    with pytest.raises(ValueError, match=re.escape(message)):
        colormap(value, DARK)


@pytest.mark.parametrize(
    "value, code",
    [
        ("Tomato", "#ff6347"),
        ("#F63", "#ff6633"),
        ("rgb(255, 99, 71)", "#ff6347"),
        ((255, 99, 71), "#ff6347"),
        (np.array([1, 0.5, 0]), "#ff8000"),
        (np.array([255, 99, 71, 255], np.uint8), "#ff6347"),
        (tuple(np.array([255, 99, 71])), "#ff6347"),
        ([np.float32(1), 0, 0], "#ff0000"),
        (cmap.Color("tomato"), "#ff6347"),
    ],
)
def test_any_solid_color_becomes_a_code(value, code):
    assert hex_color(value) == code


@pytest.mark.parametrize(
    "value",
    [
        *(None, "", "tomatoe", "#12345", "ac-dc1", "hsl(20, 150%, 90%)", (1, 2), 0.5),
        *((300, 0, 0), (-1, 0, 0), (255.0, 99, 71)),
    ],
)
def test_an_unknown_color_is_named_with_what_would_be_right(value):
    message = f"Unknown color {value!r}. Use a name such as 'tomato'"
    with pytest.raises(ValueError, match=re.escape(message)):
        hex_color(value)


@pytest.mark.parametrize("value", ["transparent", "#ff634780", (1.0, 0.4, 0.3, 0.5)])
def test_a_color_leaves_opacity_to_its_own_setting(value):
    with pytest.raises(ValueError, match="opacity has its own setting"):
        hex_color(value)


def test_things_in_order_repeat_single_colors_or_spread_along_the_map():
    labels, smooth, cyclic = (colormap(name, DARK) for name in ("tab10", "viridis", "phase"))
    np.testing.assert_array_equal(labels.each(12), labels.colors[[*range(10), 0, 1]])
    np.testing.assert_array_equal(smooth.each(3), smooth.table[[0, 128, 255]])
    np.testing.assert_array_equal(smooth.each(1), smooth.table[[128]])
    # The ends of a cyclic map look alike, so the last thing stops short of the end.
    np.testing.assert_array_equal(cyclic.each(4), cyclic.table[[0, 64, 128, 191]])
    for m in (labels, smooth, cyclic):
        assert m.each(0).shape == (0, 4)


def test_fractions_beyond_the_ends_wrap_only_on_a_cyclic_map():
    labels, smooth, cyclic = (colormap(name, DARK) for name in ("tab10", "viridis", "phase"))
    np.testing.assert_array_equal(smooth.at([-1, 0, 1, 1.25]), smooth.table[[0, 0, 255, 255]])
    np.testing.assert_array_equal(cyclic.at([-0.75, 0, 1, 1.25]), cyclic.table[[64, 0, 0, 64]])
    # Every label covers an equal share.
    shares = labels.at([-1, 0.099, 0.101, 0.95, 1, 2])
    np.testing.assert_array_equal(shares, labels.colors[[0, 0, 1, 9, 9, 9]])


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_a_share_begins_with_its_border_however_the_fraction_is_rounded(dtype):
    for m in catalog():
        if m.colors is not None:
            borders = np.arange(len(m.colors), dtype=dtype) / len(m.colors)
            np.testing.assert_array_equal(m.at(borders), m.colors)


def test_a_preview_shows_the_first_labels_or_the_whole_map():
    labels, smooth = colormap("tab10", DARK), colormap("viridis", DARK)
    np.testing.assert_array_equal(labels.strip(4), labels.colors[:4])
    np.testing.assert_array_equal(smooth.strip(4), smooth.table[[0, 85, 170, 255]])
    np.testing.assert_array_equal(labels.strip(1000), labels.table)
    np.testing.assert_array_equal(smooth.strip(1000), smooth.table)


@pytest.mark.parametrize("surface", [DARK.surface, LIGHT.surface], ids=["dark", "light"])
def test_no_line_vanishes_on_its_background(surface):
    for m in catalog():
        clear = m.clear_of(surface)
        assert m.clear_of(surface) is clear and clear.clear_of(surface) is clear
        seen = contrast(m.table, surface)
        if m.kind == "cyclic":
            assert clear is m
        elif m.colors is not None:
            kept = m.colors[seen >= 1.7]
            np.testing.assert_array_equal(clear.colors, kept if len(kept) > 1 else m.colors)
        elif (seen >= 2.2).sum() > 1:
            first, last = np.flatnonzero(seen >= 2.2)[[0, -1]]
            np.testing.assert_array_equal(clear.table[[0, -1]], m.table[[first, last]])
            # Only steps of the map between them: a blend could vanish where they do not.
            assert len(clear.table) == 256
            assert set(map(bytes, clear.table)) <= set(map(bytes, m.table[first : last + 1]))
        else:
            assert clear is m


def test_two_labels_and_the_colors_you_asked_for_always_stay():
    # A single color that is left could not tell two labels apart.
    for labels, kept in (
        (("#000000", "#ffffff", "#ff0000"), [1, 2]),
        (("#000000", "#ffffff", "#111111"), [0, 1, 2]),
    ):
        m = colormap("viz", replace(DARK, labels=labels))
        np.testing.assert_array_equal(m.clear_of(DARK.surface).colors, m.colors[kept])
    for colors in (["black", "white"], {0: "black", 1: "white"}):
        own = colormap(colors, DARK)
        assert own.clear_of(DARK.surface) is own is own.clear_of(LIGHT.surface)


@pytest.mark.parametrize("name", ["vik", "puor", "seismic"])
def test_zero_keeps_its_color_when_one_end_loses_more(name):
    m = colormap(name, DARK)
    clear = m.clear_of(DARK.surface)
    assert clear is not m
    np.testing.assert_allclose(clear.at(0.5), m.at(0.5), atol=0.02)


@pytest.mark.parametrize(
    "kind, count, dark, light",
    [
        ("angle", 0, "phase", "phase"),
        ("signed", 0, "matplotlib:coolwarm", "matplotlib:coolwarm"),
        ("density", 0, "inferno", "inferno"),
        ("number", 0, "viridis", "viridis"),
        ("label", 5, "viz", "viz"),
        ("label", 6, "ibm_dark", "ibm_light"),
        ("label", 40, "ibm_dark", "ibm_light"),
        ("row", 5, "viz", "viz"),
        ("row", 14, "ibm_dark", "ibm_light"),
        ("row", 15, "viridis", "viridis"),
    ],
)
def test_automatic_maps_suit_the_kind_and_the_number_of_things(kind, count, dark, light):
    assert automatic(kind, DARK, count).key == dark
    assert automatic(kind, LIGHT, count).key == light


def test_the_catalog_has_every_map_once():
    maps = catalog()
    families = {family(f"{m.source}:{m.name}"): m for m in maps}
    assert len(maps) == len(families) and families.keys() == {family(n) for n in full_names()}
    # The size with the most colors stands for the others.
    for name in full_names():
        assert len(families[family(name)].table) >= len(colormap(name, DARK).table)
    assert colormap("accent", DARK) in maps and colormap("accent_8", DARK) not in maps
    kinds = ["sequential", "diverging", "cyclic", "labels", "other"]
    assert list(maps) == sorted(maps, key=lambda m: (kinds.index(m.kind), m.name, m.source))


def test_a_list_of_choices_loads_no_colors(unread, monkeypatch):
    monkeypatch.setattr(cmap.Colormap, "__init__", lambda *args: pytest.fail("Read a map"))
    assert len(choices("number", DARK, "")) == 6 and choices("label", DARK, "tab")


@pytest.mark.parametrize(
    "kind, heading, order",
    [
        ("angle", "For angles", "Cyclic Sequential Diverging Labels Other"),
        ("signed", "For values around zero", "Diverging Sequential Cyclic Labels Other"),
        ("number", "For values", "Sequential Diverging Cyclic Labels Other"),
        ("density", "For values", "Sequential Diverging Cyclic Labels Other"),
        ("label", "For labels", "Labels Cyclic Sequential Diverging Other"),
        ("row", "For labels", "Labels Cyclic Sequential Diverging Other"),
    ],
)
def test_choices_start_with_what_suits_the_values(kind, heading, order):
    for p in PALETTES.values():
        (first, suited), *groups = choices(kind, p, "")
        assert first == heading and [name for name, _ in groups] == order.split()
        assert automatic(kind, p) in suited and automatic(kind, p, 6) in suited
        assert len(set(suited)) == len(suited)
        assert suited[0].kind == groups[0][0].lower()
        for name, maps in groups:
            assert maps == [m for m in catalog() if m.kind == name.lower()]


@pytest.mark.parametrize(
    "kind, text, first",
    [
        ("number", "ice", "cmocean:ice"),
        ("signed", "RdBu", "colorbrewer:rdbu"),  # although rdbu_r is suggested
        ("signed", "colorbrewer:rdbu", "colorbrewer:rdbu"),
        ("angle", "Crameri vik", "vik"),  # although viko is cyclic
        ("angle", "CET-C6", "cet_c6"),  # as colorcet writes it
        ("signed", "fir", "vispy:fire"),  # although icefire is suggested
        ("label", "tab", "tab10"),
        ("label", "viz", "viz"),
    ],
)
def test_text_finds_whole_names_first_and_each_map_once(kind, text, first):
    ((heading, maps),) = choices(kind, DARK, text)
    assert heading is None and maps[0].key == first and len(set(maps)) == len(maps)
    words = tuple(re.split("[ :]", text.lower()))
    distance = [(m.name not in words) + (not m.name.startswith(words)) for m in maps]
    assert distance == sorted(distance)


def test_every_word_narrows_the_choices():
    ((_, maps),) = choices("number", DARK, " Cyclic  CMOCEAN ")
    assert maps == [m for m in catalog() if (m.kind, m.source) == ("cyclic", "cmocean")]
    assert choices("number", DARK, "viridis cyclic") == []
