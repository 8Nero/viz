"""Exercise annotated intervals with ten minutes of synthetic sleep and behavior."""

from unittest.mock import Mock, patch

import numpy as np
import pynapple as nap
import pytest
from imgui_bundle import imgui

from tests._offscreen import (
    click,
    describe,
    draw,
    menu,
    open_viewer,
    point,
    right_click,
    send,
    sliders,
    strike,
)

pytestmark = pytest.mark.usefixtures("offscreen")


@pytest.fixture
def annotations():
    """Independent scorings, with an unscored gap during Wake and a bout across stages."""
    sleep = nap.IntervalSet(
        start=[0, 153, 183, 276, 318, 360],
        end=[152, 182, 275, 317, 359, 600],
        metadata={"stage": ["NREM", "REM", "Wake", "REM", "NREM", "Wake"]},
    )
    behavior = nap.IntervalSet(
        start=[0, 30, 60, 207, 264, 362],
        end=[29, 59, 195, 261, 362 - 1e-6, 600],
        metadata={
            "action": ["Explore", "Groom", "Feed", "Rest", "Rest", "Explore"],
            "location": ["Arena", "Nest", "Feeder", "Nest", "Nest", "Arena"],
        },
    )
    with open_viewer({"Sleep": sleep, "Behavior": behavior}, center=300, span=600) as v:
        v.group_intervals("Sleep", "stage")
        v.group_intervals("Behavior", "action", separate=True)
        draw(v)
        yield v, *v.time_panels


def legend_items(viewer):
    """Capture labels and hollow markers while still drawing the real overlays."""
    original, lists = imgui.get_background_draw_list, []

    def record():
        lists.append(Mock(wraps=original()))
        return lists[-1]

    with patch.object(imgui, "get_background_draw_list", record):
        draw(viewer)
    words = [call.args for d in lists for call in d.add_text.call_args_list]
    circles = [call.args[0] for d in lists for call in d.add_circle.call_args_list]
    return words, circles


def test_two_interval_sets_share_time_but_navigate_independently(annotations):
    v, sleep, behavior = annotations
    assert not v.cameras and not v.loader.decoders
    assert (v.start, v.center, v.stop, v.span) == (0, 300, 600, 600)
    assert sleep.lanes == 1 and behavior.lanes == 4
    assert "stage   REM" in describe(sleep, 300, 0)
    assert "action   Rest" in describe(behavior, 300, 0)

    # The same bout continues across the transition from REM to NREM.
    v.seek(300, span=60)
    draw(v)
    np.testing.assert_array_equal(sleep.primary.data.ids, [2, 3, 4])
    np.testing.assert_array_equal(behavior.primary.data.ids, [4])
    np.testing.assert_allclose(behavior.primary.data.bounds, [[-30, 30]])
    assert "location   Nest" in describe(behavior, 320, 0)
    point(v, y=100)
    strike(v, "n")
    assert v.center == 318 and "stage   NREM" in describe(sleep, v.center, 0)
    point(v, y=500)
    strike(v, "n")
    assert v.center == 362 and "action   Explore" in describe(behavior, v.center, 0)

    v.seek(201, span=10)
    draw(v)
    assert "stage   Wake" in describe(sleep, 201, 0)
    assert not behavior.graphic.visible and behavior.track.interval_at(201) is None
    assert behavior.track.neighbor(201, True) == 207


def test_category_and_filter_are_local_and_preserve_layout(annotations, widgets):
    v, sleep, behavior = annotations
    stages, actions = sleep.track.groups, behavior.track.groups
    sizes = [p.subplot.viewport.rect for p in v.time_panels]
    assert stages.field == "stage" and actions.field == "action"
    loaded = behavior.primary.data
    sliders(v, widgets, "Color by", "Field", "location", y=500)
    assert behavior.interval_colors.categories.field == "location" and actions.field == "action"
    assert stages.field == "stage" and behavior.primary.data is loaded
    click(v, ((200, 100), (200, 100)))
    widgets.clear()
    sliders(v, widgets, "View", "Rows by category", y=100)
    assert sleep.lanes == 3 and behavior.lanes == 4
    sliders(v, widgets, "Filter", "REM", y=100)
    assert sleep.lanes == 2 and behavior.lanes == 4
    assert sizes == [p.subplot.viewport.rect for p in v.time_panels]
    assert len(stages.starts) == 4
    assert sleep.track.interval_at(300) is None
    assert actions.shown.all() and behavior.primary.data is loaded
    assert behavior.track.interval_at(300) == pytest.approx((264, 362 - 1e-6))
    menu(v, widgets, "Show all")
    assert stages.shown.all() and sleep.lanes == 3
    sliders(v, widgets, "View", "Single row", y=100)
    assert sleep.lanes == 1 and behavior.lanes == 4
    assert sleep.graphic.visible and (v.center, v.span) == (300, 600)
    sliders(v, widgets, "Category", "location", y=500)
    assert behavior.track.groups.names == ("Arena", "Nest", "Feeder")
    assert behavior.interval_colors.categories is None and behavior.lanes == 3
    assert behavior.track.groups.field == "location"
    assert "action   Rest" in describe(behavior, 300, 0)
    assert "location   Nest" in describe(behavior, 300, 0)
    sliders(v, widgets, "Category", "action", y=500)
    assert behavior.track.groups.field == "action" and stages.field == "stage"
    assert sizes == [p.subplot.viewport.rect for p in v.time_panels]


def test_interval_labels_and_legend_follow_available_space(annotations, widgets):
    v, sleep, behavior = annotations
    layer = sleep.primary

    def read_text():
        words, _ = legend_items(v)
        height = sleep.subplot.viewport.rect[3]
        header = {s for (_, y), _, s in words if y < 24}
        bands = {s for (_, y), _, s in words if 24 <= y < height}
        return header, bands

    header, bands = read_text()
    assert bands == {"Wake", "NREM", "REM"}
    assert any("REM" in item for item in header)
    sliders(v, widgets, "Category labels")
    assert not layer.show_labels and behavior.primary.show_labels
    assert not read_text()[1]
    assert "#3" in describe(sleep, 300, 0)

    # Drag the divider up, then restore the full key without resetting the labels.
    y = behavior.subplot.frame.rect[1]
    point(v, 200, y)
    send(v, "pointer_down", x=200, y=y, button=1, buttons=(1,))
    send(v, "pointer_move", x=200, y=100, button=0, buttons=(1,))
    send(v, "pointer_up", x=200, y=100, button=1, buttons=())
    assert sleep.subplot.viewport.rect[3] <= 100
    assert read_text()[0] == {"Sleep"}
    assert layer.edges(0)[0] * layer.strip_height >= 24
    v.reset_layout()
    draw(v)
    assert read_text() == (header, set())
    v.figure.canvas.set_logical_size(260, 680)
    draw(v)
    assert read_text()[0] == {"Sleep"}


def test_legend_marks_a_hidden_category_with_a_hollow_dot(annotations):
    from viz.theme import u32

    v, _, _ = annotations
    v.set_category_visible("Behavior", "Rest", False)
    draw(v)
    words, circles = legend_items(v)
    names = [(x + 8, y - 7) for x, y in circles]
    marked = {(text, color) for pos, color, text in words if pos in names}
    assert marked == {("Rest", u32(v.controls.colors.hint))}


def test_fit_uses_the_pointed_row_and_original_bounds(annotations, widgets):
    v, sleep, behavior = annotations
    v.seek(300, span=10)
    draw(v)
    _, top, width, h = behavior.subplot.viewport.rect
    click(v, ((18, top + 12), (18, top + 12)))
    draw(v)
    assert "Category" in widgets
    menu(v, widgets, "Category labels")
    # There is a Rest bout, but no Explore bout at this time.
    right_click(v, width / 2, top + 0.20 * h)
    assert "Fit interval" not in widgets
    rest = behavior.track.groups.code_for("Rest")
    edges = behavior.primary.edges(rest)
    geometry = behavior.graphic.positions.value.copy()
    for mode in ("axes", "none", "bars"):
        v.guides = mode
        draw(v)
        assert behavior.primary.edges(rest) == edges
        np.testing.assert_array_equal(behavior.graphic.positions.value, geometry)
    right_click(v, width / 2, top + np.mean(edges) * h)
    menu(v, widgets, "Fit interval")
    start, end = behavior.track.support[4]
    assert v.center == pytest.approx((start + end) / 2)
    assert v.span == pytest.approx(1.16 * (end - start))
    assert sleep.track.interval_at(v.center) is not None
    assert "#4" in describe(behavior, 300, 0)
    assert "·   98 s" in describe(behavior, 300, 0)
