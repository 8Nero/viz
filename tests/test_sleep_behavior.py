"""Exercise annotated intervals with ten minutes of synthetic sleep and behavior."""

from unittest.mock import Mock

import numpy as np
import pytest
from imgui_bundle import imgui

from examples import sleep_behavior
from tests._offscreen import click, draw, menu, point, right_click, send, sliders

pytestmark = pytest.mark.usefixtures("offscreen")


def test_two_interval_sets_share_time_but_navigate_independently():
    v = sleep_behavior.demo()
    try:
        draw(v)
        sleep, behavior = v.time_panels
        assert not v.cameras and not v.loader.decoders
        assert (v.start, v.center, v.stop, v.span) == (0, 300, 600, 600)
        assert sleep.lanes == 1 and behavior.lanes == 4
        assert "stage   REM" in sleep.describe(300, 0)
        assert "action   Rest" in behavior.describe(300, 0)

        # The same bout continues across the transition from REM to NREM.
        v.seek(300, span=60)
        draw(v)
        np.testing.assert_array_equal(sleep.bands.ids, [6, 7, 8])
        np.testing.assert_array_equal(behavior.bands.ids, [8])
        np.testing.assert_allclose(behavior.bands.bounds, [[-30, 30]])
        assert "location   Nest" in behavior.describe(320, 0)
        point(v, y=100)
        send(v, "key_down", key="n")
        send(v, "key_up", key="n")
        assert v.center == 318 and "stage   NREM" in sleep.describe(v.center, 0)
        point(v, y=500)
        send(v, "key_down", key="n")
        send(v, "key_up", key="n")
        assert v.center == 362 and "action   Explore" in behavior.describe(v.center, 0)

        v.seek(201, span=10)
        draw(v)
        assert "stage   Wake" in sleep.describe(201, 0)
        assert not behavior.graphic.visible and behavior.track.interval_at(201) is None
        assert behavior.track.neighbor(201, True) == 207
    finally:
        v.close()


def test_category_and_filter_are_local_and_preserve_layout(widgets):
    v = sleep_behavior.demo()
    try:
        draw(v)
        sleep, behavior = v.time_panels
        stages, actions = sleep.track.groups, behavior.track.groups
        sizes = [p.subplot.viewport.rect for p in v.time_panels]
        assert not v.cameras and not v.loader.decoders
        assert stages.field == "stage" and actions.field == "action"
        loaded = behavior.bands
        sliders(v, widgets, "Color by", "Field", "location", y=500)
        assert (
            behavior.interval_colors.categories.field == "location"
            and actions.field == "action"
        )
        assert stages.field == "stage" and behavior.bands is loaded
        click(v, ((200, 100), (200, 100)))
        widgets.clear()
        sliders(v, widgets, "View", "Rows by category", y=100)
        assert sleep.lanes == 3 and behavior.lanes == 4
        sliders(v, widgets, "Filter", "REM", y=100)
        assert sleep.lanes == 2 and behavior.lanes == 4
        assert sizes == [p.subplot.viewport.rect for p in v.time_panels]
        assert len(stages.starts) == 10
        assert sleep.track.interval_at(300) is None
        assert actions.shown.all() and behavior.bands is loaded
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
        assert "action   Rest" in behavior.describe(300, 0)
        assert "location   Nest" in behavior.describe(300, 0)
        sliders(v, widgets, "Category", "action", y=500)
        assert behavior.track.groups.field == "action" and stages.field == "stage"
        assert sizes == [p.subplot.viewport.rect for p in v.time_panels]
    finally:
        v.close()


def test_interval_labels_and_legend_follow_available_space(widgets, monkeypatch):
    v = sleep_behavior.demo()
    try:
        draw(v)
        sleep, behavior = v.time_panels
        layer = sleep.primary
        original = imgui.get_background_draw_list
        text = []

        def record():
            draw_list = original()
            wrapped = Mock(wraps=draw_list)

            def add_text(pos, color, label):
                if pos[1] < sleep.subplot.viewport.rect[3]:
                    text.append((pos[1], label))
                draw_list.add_text(pos, color, label)

            wrapped.add_text = add_text
            return wrapped

        def read_text():
            text.clear()
            draw(v)
            return ({s for y, s in text if y < 24}, {s for y, s in text if y >= 24})

        monkeypatch.setattr(imgui, "get_background_draw_list", record)
        header, bands = read_text()
        assert bands == {"Wake", "NREM", "REM"}
        assert any("REM" in item for item in header)
        sliders(v, widgets, "Category labels")
        assert not layer.show_labels and behavior.primary.show_labels
        assert not read_text()[1]
        assert "#7" in sleep.describe(300, 0)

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
    finally:
        v.close()


def test_legend_marks_a_hidden_category_with_a_hollow_dot(monkeypatch):
    from viz.theme import u32

    v = sleep_behavior.demo()
    original, lists = imgui.get_background_draw_list, []

    def record():
        lists.append(Mock(wraps=original()))
        return lists[-1]

    try:
        v.set_category_visible("Behavior", "Rest", False)
        draw(v)
        monkeypatch.setattr(imgui, "get_background_draw_list", record)
        draw(v)
        circles = [call.args[0] for d in lists for call in d.add_circle.call_args_list]
        names = [(x + 8, y - 7) for x, y in circles]
        words = [call.args for d in lists for call in d.add_text.call_args_list]
        marked = {(text, color) for pos, color, text in words if pos in names}
        assert marked == {("Rest", u32(v.controls.colors.hint))}
    finally:
        v.close()


def test_fit_uses_the_pointed_row_and_original_bounds(widgets):
    v = sleep_behavior.demo()
    try:
        v.seek(300, span=10)
        draw(v)
        sleep, behavior = v.time_panels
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
        start, end = behavior.track.support[8]
        assert v.center == pytest.approx((start + end) / 2)
        assert v.span == pytest.approx(1.16 * (end - start))
        assert sleep.track.interval_at(v.center) is not None
        assert "#8" in behavior.describe(300, 0)
        assert "·   98 s" in behavior.describe(300, 0)
    finally:
        v.close()
