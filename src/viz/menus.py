"""Panel settings, layer actions and searchable lists for the active representation."""

import math
from functools import partial

from imgui_bundle import icons_fontawesome_6 as icons
from imgui_bundle import imgui

from . import theme
from .theme import u32

FONT_SIZE = 14
ICON = 24, 22  # hit target of a bare glyph
SHORT_LIST = 12  # longer lists get a search field and a scrolling viewport
HEADER = object()
DURATION = object()  # a real metadata column can also be named "Duration"
CATEGORY_MAPS = [(HEADER, "Categories"), *((p, p) for p in theme.CATEGORIES)]
NUMERIC_MAPS = [
    *CATEGORY_MAPS,
    (HEADER, "Cyclic"),
    *((p, "shifted" if p == "twilight_shifted" else p) for p in theme.CYCLIC),
    (HEADER, "Perceptually uniform"),
    *((p, p) for p in theme.UNIFORM),
    (HEADER, "Sequential"),
    *((p, p) for p in theme.SEQUENTIAL),
]


def widget_label(text, role, index=""):
    """Show literal hashes, then give ImGui an ID independent of the visible text."""
    # ImGui hides everything after ##. A zero-width space breaks up user-supplied
    # hashes, including a trailing # immediately before our own ### ID marker.
    literal = str(text).replace("#", "#\u200b")
    return f"{literal}###{role}{index}"


def _choice(label, active):
    """Check the current option and only apply a change when another is chosen."""
    return imgui.menu_item(label, "", active)[0] and not active


class PanelMenus:
    """One set of popups shared by the panels of a single figure."""

    def __init__(self, controls):
        self.ui = controls
        self.viewer = controls.viewer
        self._limits = [0.0, 1.0]  # manual range being edited
        self._trail = 0.0
        self._editing_axis = None
        self._picker_source = None
        self._query = ""
        self._matches = ()

    def start_frame(self):
        self.color_clicked = False
        self.settings_clicked = False
        self.layer_clicked = None
        self.band_clicked = False

    def draw(self, view):
        panel = view in self.viewer.panels
        imgui.push_style_var(imgui.StyleVar_.window_padding, (10, 8))
        imgui.push_style_var(imgui.StyleVar_.item_spacing, (4, 6))
        # Hover opens a submenu before the click. In narrow windows the two can
        # overlap, so pressing its parent must not bring it back over the choices.
        if self.settings_clicked:
            imgui.open_popup("##adjust")
        flags = 0 if self.settings_clicked else imgui.WindowFlags_.no_bring_to_front_on_focus
        if imgui.begin_popup("##adjust", flags):
            if panel:
                self._panel_menu(view)
            else:
                if imgui.menu_item("Fit camera", "", False)[0]:
                    view.reset()
                if view.points is not None:
                    _, view.show_points = imgui.checkbox("Pose points", view.show_points)
                if view.connections is not None:
                    _, view.show_connections = imgui.checkbox(
                        "Connections", view.show_connections
                    )
                self._layout_menu(view)
            imgui.end_popup()
        if self.color_clicked:
            imgui.open_popup("##colors")
        if imgui.begin_popup("##colors"):
            if panel and view.heatmap:
                self._image_menu(view)
            elif panel and view.state is None and view.mapping:
                self._color_menu(view)
            else:
                imgui.close_current_popup()
            imgui.end_popup()
        # A legend click and the Layers fallback open the same top-level popup.
        # Resolve the placement again in case Python changed the panel meanwhile.
        if self.layer_clicked is not None:
            self._layer_name = self.layer_clicked
            imgui.open_popup("##layer")
        if imgui.begin_popup("##layer"):
            layer = view.layers.get(self._layer_name)
            if layer is None or view.state is not None or layer not in view.time_layers:
                imgui.close_current_popup()
            else:
                imgui.push_id(self.ui.view_ids[layer.name])
                imgui.push_style_var(imgui.StyleVar_.item_spacing, (6, 3))
                self._layer_popup(layer)
                imgui.pop_style_var()
                imgui.pop_id()
            imgui.end_popup()
        if self.band_clicked:
            imgui.open_popup("##interval")
        if imgui.begin_popup("##interval"):
            self._interval_popup(*self.band_target)
            imgui.end_popup()
        imgui.pop_style_var(2)

    def _interval_popup(self, layer, row):
        track = layer.track
        if (
            not layer.enabled
            or layer.panel.layers.get(layer.name) is not layer
            or (track.groups and not track.groups.shown[track.groups.codes[row]])
        ):
            imgui.close_current_popup()
            return
        start, end = track.support[row]
        imgui.text_disabled(layer.name)
        imgui.separator()
        if imgui.menu_item("Fit interval", "", False, bool(end > start))[0]:
            self.viewer.jump(start + (end - start) / 2, 1.16 * (end - start))

    def _layout_menu(self, view):
        v = self.viewer
        tiles = v.tiles
        if v.maximized or len(tiles) + len(v.time_panels) < 2:
            return
        imgui.separator()
        if not imgui.begin_menu("Layout"):
            return
        spatial = view in tiles
        group = tiles if spatial else v.time_panels
        i = group.index(view)
        labels = ("Move left", "Move right") if spatial else ("Move up", "Move down")
        if len(group) > 1:
            for label, j in zip(labels, (i - 1, i + 1)):
                if imgui.menu_item(label, "", False, 0 <= j < len(group))[0]:
                    v._move(view, j)
        if tiles and v.time_panels:
            label = "Spatial views above" if v.spatial_below else "Spatial views below"
            if imgui.menu_item(label, "", False)[0]:
                v.layout.flip_spatial_row()
        if imgui.menu_item("Reset layout", "", False)[0]:
            v.reset_layout()
        imgui.end_menu()

    def _panel_menu(self, panel):
        if panel.track.is_frame and imgui.begin_menu("View"):
            active = panel.view_type
            columns = panel.track.state_columns
            if _choice("Traces", active == "Traces"):
                self.viewer.set_traces(panel.name)
            if _choice("Image", active == "Image"):
                self.viewer.set_heatmap(panel.name, **panel.image_options)
            imgui.set_item_tooltip("Time across, channels down, color shows the value")
            if len(columns) >= 2:
                if _choice("Trajectory", active == "Trajectory"):
                    options = panel.trajectory_options
                    if not options:
                        x, y = panel.track.labels[columns[:2]]
                        options = {"x": x, "y": y}
                    self.viewer.set_state_space(panel.name, **options)
                imgui.set_item_tooltip("Follow two columns as X and Y over time")
            imgui.end_menu()
        if panel.state is None:
            self._time_menu(panel)
        else:
            imgui.separator()
            self._trajectory_menu(panel)
        self._layout_menu(panel)

    def _trajectory_menu(self, panel):
        reader = panel.state.reader
        options = panel.state.options
        equal = options["equal_aspect"]
        apply = partial(self.viewer.set_state_space, panel.name, **options)
        self._trajectory_axes(reader, apply)
        if self._editing_axis is not None:
            return
        if imgui.begin_menu("Trail"):
            trail = reader.trail
            if _choice("Visible window", trail is None):
                apply(trail=None)
            if _choice("Current point only", trail == 0):
                apply(trail=0)
            imgui.separator()
            if imgui.is_window_appearing():
                self._trail = trail or self.viewer.span / 2
            imgui.set_next_item_width(96)
            _, self._trail = imgui.input_double("seconds", self._trail, 0, 0, "%.6g")
            valid = math.isfinite(self._trail) and self._trail > 0
            if imgui.menu_item("Show trail", "", bool(trail), valid)[0]:
                apply(trail=self._trail)
            imgui.end_menu()
        if imgui.begin_menu("Reference"):
            reference = reader.reference
            if _choice("None", reference is None):
                apply(reference=None)
            if imgui.menu_item("Use visible window", "", False)[0]:
                apply(reference=self.viewer.window.interval())
            if _choice("Full support", reference is reader.support):
                apply(reference=reader.support)
            imgui.set_item_tooltip("Read both columns over the full recording")
            for i, track in enumerate(self.viewer.intervals):
                if _choice(widget_label(track.name, "epoch", i), reference is track.source):
                    apply(reference=track.source)
            imgui.end_menu()
        if imgui.menu_item("Equal aspect", "", equal)[0]:
            apply(equal_aspect=not equal)
        if imgui.menu_item("Fit camera", "", False)[0]:
            self.viewer.refit(panel.name)

    def _trajectory_axes(self, reader, apply):
        names = reader.track.column_names
        columns = reader.track.state_columns
        if imgui.is_window_appearing():
            self._editing_axis = None
        width = min(112, (imgui.get_io().display_size.x - 36) / 2)
        for axis, label in enumerate(("X", "Y")):
            if axis:
                imgui.same_line()
            title = f"{label}   {names[reader.indices[axis]]}"
            active = self._editing_axis == axis
            imgui.push_style_color(imgui.Col_.button, u32(self.ui.colors.rail))
            if active:
                imgui.push_style_color(imgui.Col_.text, u32(self.ui.colors.accent_text))
            if imgui.button(widget_label(title, "axis", axis), (width, 0)):
                self._editing_axis = None if active else axis
                self._picker_source = None
            imgui.pop_style_color(2 if active else 1)
            imgui.set_item_tooltip(f"{title} · Choose the other axis’s column to swap")
        axis = self._editing_axis
        if axis is None:
            return
        for i in self._picker(names, f"{'XY'[axis]} columns", columns):
            item = widget_label(names[i], "coordinate", i)
            if not imgui.menu_item(item, "", i == reader.indices[axis])[0]:
                continue
            if i != reader.indices[axis]:
                pair = list(reader.columns)
                if i == reader.indices[1 - axis]:
                    pair.reverse()
                else:
                    pair[axis] = reader.track.labels[i]
                apply(x=pair[0], y=pair[1])
            # A menu item inside the scrolling child does not auto-close.
            imgui.close_current_popup()

    def _time_menu(self, panel):
        if panel.track.kind == "intervals":
            self._interval_menu(panel.primary)
        if panel.track.is_frame and imgui.begin_menu("Columns"):
            self._column_menu(panel)
            imgui.end_menu()
        link = self.viewer._probe_for.get(panel.name)
        if link:
            window = self.ui.probe_windows[link]
            if imgui.menu_item("Probe…", "", window.visible)[0]:
                window.visible = not window.visible
        if panel.can_adjust_gain:
            self._scale_menu(panel)
        if panel.track.fields:
            if imgui.begin_menu("Sort by"):
                v = self.viewer
                if imgui.menu_item("Original order", "", panel.sort_field is None)[0]:
                    v.sort_by(panel.name, None)
                for i, field in enumerate(panel.track.fields):
                    if _choice(widget_label(field, "sort", i), panel.sort_field == field):
                        v.sort_by(panel.name, field, descending=panel.descending)
                if imgui.menu_item(
                    "Descending", "", panel.descending, panel.sort_field is not None
                )[0]:
                    v.sort_by(panel.name, panel.sort_field, descending=not panel.descending)
                imgui.end_menu()
            if not panel.heatmap and imgui.begin_menu("Color by"):
                self._color_menu(panel)
                imgui.end_menu()
        if panel.heatmap:
            imgui.separator()
            self._image_menu(panel)
            imgui.separator()
        if imgui.begin_menu("Layers"):
            self._layers(panel)
            imgui.end_menu()

    def _scale_menu(self, panel):
        imgui.separator()
        imgui.align_text_to_frame_padding()
        imgui.text("Gain")
        imgui.set_item_tooltip(self.ui.shortcuts["amplitude"].tip)
        imgui.same_line(0, 10)
        if self.ui.icon(icons.ICON_FA_MINUS, "Halve gain"):
            panel.amplitude(-1)
        # Keep both buttons stationary when the gain changes digit count.
        readout = f"{panel.scale.gain:g}×"
        width = imgui.calc_text_size("0.03125×").x
        start = imgui.get_item_rect_max().x - imgui.get_window_pos().x
        imgui.same_line(start + (width - imgui.calc_text_size(readout).x) / 2)
        imgui.text(readout)
        imgui.same_line(start + width)
        if self.ui.plus("more", "Double gain"):
            panel.amplitude(1)
        imgui.same_line()
        if imgui.button("Fit"):
            self.viewer.refit(panel.name)
        imgui.set_item_tooltip("Reset gain, unlock and fit visible samples")
        scale = panel.scale
        shared = not scale.independent
        if imgui.get_io().display_size.x >= 300:
            imgui.same_line(0, 8)
        changed, locked = imgui.checkbox("Lock range", scale.locked)
        if changed:
            self.viewer.set_scale(
                panel.name, "shared" if shared else "independent", locked=locked
            )
        imgui.set_item_tooltip(
            "Keep the current fit when larger peaks appear. Gain still works."
        )
        can_choose = len(panel.labels) > 1 or not shared
        title = "Scale"
        if can_choose:
            title += "    Shared" if shared else "    Per row"
        if imgui.begin_menu(widget_label(title, "scale")):
            if can_choose:
                if _choice("Shared", shared):
                    self.viewer.set_scale(panel.name)
                if _choice("Per row", not shared):
                    self.viewer.set_scale(panel.name, "independent")
                imgui.separator()
            if shared:
                limits = (scale.center - scale.spacing / 2, scale.center + scale.spacing / 2)
                if self._edit_limits("traces", limits, panel.unit):
                    self.viewer.set_scale(panel.name, limits=self._limits)
            imgui.end_menu()
        imgui.separator()

    def _edit_limits(self, role, limits, unit="", *, reset=False):
        if imgui.is_window_appearing() or reset:
            imgui.set_next_item_open(False)
        if not imgui.tree_node(widget_label("Manual limits", role)):
            return False
        if imgui.is_item_toggled_open():
            self._limits = list(limits or (0, 1))
        apply = self._manual_limits(unit or "Range")
        imgui.tree_pop()
        return apply

    def _picker(self, names, kind, positions=None):
        """Yield visible source positions. Only a changed search scans the labels."""
        if positions is None:
            positions = range(len(names))
        size = imgui.get_io().display_size
        row = imgui.get_frame_height_with_spacing()
        # Scroll the choices, never their controls or the shared filter heading.
        room = size.y - imgui.get_cursor_pos_y() - 24
        search = len(positions) > SHORT_LIST
        if not search and len(positions) * row <= room:
            yield from positions
            return

        source = id(names), kind
        reset = imgui.is_window_appearing() or self._picker_source != source
        if reset:
            self._picker_source = source
            self._query = ""
            self._matches = positions
        width = min(228, size.x - 36)
        changed = False
        if search:
            room -= row
            imgui.set_next_item_width(width)
            changed, self._query = imgui.input_text_with_hint(
                "##filter", f"Search {kind}", self._query
            )
        height = min(9 * row, size.y * 0.45, max(row, room))
        if changed:
            query = self._query.casefold()
            self._matches = (
                [i for i in positions if query in names[i].casefold()] if query else positions
            )
        if reset or changed:
            imgui.set_next_window_scroll((0, 0))
        flags = imgui.WindowFlags_.horizontal_scrollbar
        if imgui.begin_child("##matches", (width, height), 0, flags):
            if self._matches:
                clipper = imgui.ListClipper()
                clipper.begin(len(self._matches))
                while clipper.step():
                    yield from self._matches[clipper.display_start : clipper.display_end]
            else:
                imgui.text_disabled("No matches")
        imgui.end_child()

    def _column_menu(self, panel):
        link = self.viewer._probe_for.get(panel.name)
        if link:
            label = widget_label(f"Follow {link.probe.name}", "follow")
            self.ui.probe_windows[link].target_checkbox(self.viewer, panel.name, label)
            imgui.set_item_tooltip(
                "Changing the selected columns stops following the probe. "
                "Check again to use its current contacts and row step."
            )
            imgui.separator()
        if imgui.button("Show all"):
            self.viewer.set_columns(panel.name)
            if not link:
                imgui.close_current_popup()
        names = panel.track.column_names
        for i in self._picker(names, "columns"):
            selected = i in panel.column_set
            imgui.begin_disabled(selected and len(panel.columns) == 1)
            changed, on = imgui.checkbox(widget_label(names[i], "column", i), selected)
            imgui.end_disabled()
            imgui.set_item_tooltip("Alt-click to show only this column")
            if changed:
                if imgui.get_io().key_alt:
                    columns = {i}
                elif on:
                    columns = panel.column_set | {i}
                else:
                    columns = panel.column_set - {i}
                self.viewer._select_columns(panel, tuple(sorted(columns)))

    def _manual_limits(self, title):
        imgui.separator()
        imgui.text_disabled(title)
        for i, label in enumerate(("Low", "High")):
            imgui.set_next_item_width(104)
            _, self._limits[i] = imgui.input_double(label, self._limits[i], 0, 0, "%.8g")
        lo, hi = self._limits
        valid = math.isfinite(lo) and math.isfinite(hi) and lo < hi
        return imgui.menu_item("Apply limits", "", False, valid)[0]

    def _combo(self, label, entries, active, *, swatches=False, automatic=None):
        imgui.set_next_item_width(172)
        pos = imgui.get_cursor_screen_pos()
        draw = imgui.get_window_draw_list()
        result = active
        text = next(name for key, name in entries if key == active)
        flags = imgui.ComboFlags_.height_large
        if imgui.begin_combo(
            label, "" if swatches else str(text).replace("#", "#\u200b"), flags
        ):
            for i, (key, name) in enumerate(entries):
                if key is HEADER:
                    imgui.separator_text(name)
                    continue
                indent = round(70 / imgui.calc_text_size(" ").x) if swatches else 0
                item = " " * indent + str(name)
                if imgui.selectable(widget_label(item, "item", i), key == active)[0]:
                    result = key
                if key == active and not imgui.is_item_visible():
                    imgui.set_item_default_focus()
                if swatches:
                    x, y = imgui.get_item_rect_min()
                    popup = imgui.get_window_draw_list()
                    self._swatch(popup, automatic if key == "auto" else key, x + 4, y + 4)
                    if key == active:
                        right = imgui.get_item_rect_max().x
                        popup.add_text(
                            (right - 16, y + 2), u32(self.ui.colors.accent), icons.ICON_FA_CHECK
                        )
            imgui.end_combo()
        if swatches:
            self._swatch(draw, automatic if active == "auto" else active, pos.x + 5, pos.y + 5)
            draw.add_text((pos.x + 74, pos.y + 4), u32(self.ui.colors.text), text)
        return result

    def _swatch(self, draw, key, x, y):
        colors = self.ui.colors.events if key == "viz" else theme.preview(key)
        for i, color in enumerate(colors):
            draw.add_rect_filled(
                (x + i * 62 / len(colors), y),
                (x + (i + 1) * 62 / len(colors), y + 11),
                u32(color),
            )

    def _color_menu(self, panel):
        mapping = panel.mapping
        fields = [(None, "Default")] + [(f, f) for f in panel.track.fields]
        field = self._combo("Field", fields, mapping.field if mapping else None)
        if field is None:
            if mapping:
                self.viewer.color_by(panel.name, None)
            return
        choices = NUMERIC_MAPS if field in panel.track.numeric_fields else CATEGORY_MAPS
        current = panel.row_palette(field)
        palette = self._combo("Colormap", choices, current, swatches=True)
        apply = partial(self.viewer.color_by, panel.name, field, palette=palette)
        changed = not mapping or mapping.field != field or palette != current
        if changed:
            apply(limits=panel.row_limits(field, palette))
            mapping = panel.mapping
        if mapping.mode == "categorical":
            return
        imgui.separator()
        if mapping.mode == "cyclic":
            lo, hi = mapping.limits
            end = "2π" if hi == math.tau else f"{hi:g}"
            if imgui.begin_menu(widget_label(f"Cycle    {lo:g} – {end}", "period")):
                if imgui.is_window_appearing():
                    self._limits = list(mapping.limits)
                for label, stop in (("0 – 2π", math.tau), ("0 – 360", 360)):
                    if _choice(label, mapping.limits == (0, stop)):
                        apply(limits=(0, stop))
                if self._manual_limits("One full cycle"):
                    apply(limits=self._limits)
                imgui.end_menu()
        else:
            if _choice("Use data range", not mapping.fixed):
                apply()
            if self._edit_limits("rows", mapping.limits, reset=changed):
                apply(limits=self._limits)

    def _image_menu(self, panel):
        heat = panel.heatmap
        mapping = heat.mapping
        stats = [("mean", "Mean"), ("rms", "RMS")]
        statistic = self._combo("Values", stats, heat.statistic)
        palettes = [(p, p) for p in mapping.palettes]
        palette = self._combo(
            "Colormap", palettes, mapping.palette, swatches=True, automatic=mapping.automatic
        )
        if imgui.menu_item("Fit visible values", "", False)[0]:
            self.viewer.refit(panel.name)
        manual = self._edit_limits(
            "image", mapping.limits, panel.unit, reset=statistic != heat.statistic
        )
        if manual or statistic != heat.statistic:
            self.viewer.set_heatmap(
                panel.name,
                statistic=statistic,
                palette=palette,
                limits=self._limits if manual else None,
            )
        elif palette != mapping.palette:
            mapping.set_palette(palette)
            heat.recolor()

    def _layer_row(self, layer, *, direct=False):
        panel = layer.panel
        viewer = self.viewer
        label = f"Show on {panel.name}" if direct else layer.name
        changed, visible = imgui.checkbox(widget_label(label, "layer"), layer.visible)
        if changed:
            viewer.set_layer_visible(panel.name, layer.name, visible)
        if (
            layer.track.kind != "events"
            and layer is not panel.heatmap
            and layer.track.groups is None
            and (layer.track.kind != "intervals" or layer.owner.interval_colors.indices is None)
            and not (layer is panel.primary and panel.mapping)
        ):
            imgui.same_line()
            self._layer_color(panel, layer)
        if layer is panel.primary:
            return
        if layer.track is viewer._automatic:
            imgui.same_line()
            if imgui.button("Pin here"):
                viewer.add_layer(panel.name, source=layer.name)
            imgui.set_item_tooltip("These bands follow the first time plot until pinned.")
        imgui.same_line()
        if self.ui.icon(icons.ICON_FA_XMARK, f"Remove {layer.name} from {panel.name}"):
            viewer.remove_layer(panel.name, layer.name)
            if direct:
                imgui.close_current_popup()

    def _layer_popup(self, layer):
        """Keep placement controls local and the source filter visible while scrolling."""
        imgui.text(layer.name)
        self._layer_row(layer, direct=True)
        track = layer.track
        if track.kind != "intervals" or layer.name not in layer.panel.layers:
            return
        imgui.separator()
        fields = track.interval_fields
        groups = track.groups
        if fields:
            active = groups.field if groups else None
            choices = [(None, "None")] + [(f, f) for f in fields]
            field = self._combo("Category", choices, active)
            if field != active:
                self.viewer.group_intervals(
                    layer.name, field, separate=bool(groups and groups.separate)
                )
                groups = track.groups
        if groups and layer.panel.track.kind == "intervals":
            _, layer.show_labels = imgui.checkbox("Category labels", layer.show_labels)
            changed, separate = imgui.checkbox("Rows by category", groups.separate)
            if changed:
                self.viewer.group_intervals(layer.name, groups.field, separate=separate)
        if not groups:
            self._interval_colors(layer, fields)
            return
        if imgui.is_window_appearing():
            imgui.set_next_item_open(False)
        if imgui.tree_node("Color by"):
            self._interval_colors(layer, fields)
            imgui.tree_pop()
        self._interval_filter(layer, groups)

    def _layers(self, panel):
        viewer = self.viewer
        for layer in panel.time_layers:
            imgui.push_id(self.ui.view_ids[layer.name])
            self._layer_row(layer)
            imgui.pop_id()
        candidates = []
        for source in viewer.panels:
            if source.name not in panel.layers:
                kind, issue = viewer.layer_option(panel, source)
                if not issue:
                    candidates.append((source, kind))
        if candidates and imgui.begin_menu("Add layer"):
            for source, kind in candidates:
                hint = "Bands" if kind == "bands" else "Trace · shared scale"
                item = widget_label(source.name, "add", self.ui.view_ids[source.name])
                if imgui.menu_item(item, hint, False)[0]:
                    viewer.add_layer(panel.name, source=source.name)
            imgui.end_menu()
        for layer in panel.interval_layers:
            if layer is panel.primary:
                continue
            index = self.ui.view_ids[layer.name]
            suffix = "categories" if layer.track.interval_fields else "colors"
            title = widget_label(f"{layer.name} {suffix}", "categories", index)
            if imgui.menu_item(title, "", False)[0]:
                self.layer_clicked = layer.name
        targets = panel.jump_targets
        if len(targets) > 1 and imgui.begin_menu("Jump and loop"):
            selected = panel.interval
            for track in targets:
                item = widget_label(track.name, "navigate", self.ui.view_ids[track.name])
                if imgui.menu_item(item, "", track is selected)[0]:
                    viewer.select_interval(panel.name, track.name)
            imgui.end_menu()

    def _interval_menu(self, layer):
        track = layer.track
        groups = track.groups
        fields = track.interval_fields
        if groups and imgui.begin_menu("View"):
            for separate, label in [(False, "Single row"), (True, "Rows by category")]:
                if _choice(label, separate == groups.separate):
                    self.viewer.group_intervals(layer.name, groups.field, separate=separate)
            imgui.end_menu()
        if fields and imgui.begin_menu("Category"):
            if _choice("None", groups is None):
                self.viewer.group_intervals(layer.name)
            for i, field in enumerate(fields):
                if _choice(
                    widget_label(field, "field", i),
                    groups is not None and field == groups.field,
                ):
                    self.viewer.group_intervals(
                        layer.name, field, separate=bool(groups and groups.separate)
                    )
            imgui.end_menu()
        groups = track.groups
        if groups and imgui.begin_menu("Filter"):
            self._interval_filter(layer, groups)
            imgui.end_menu()
        if groups and imgui.menu_item("Category labels", "", layer.show_labels)[0]:
            layer.show_labels = not layer.show_labels
        if imgui.begin_menu("Color by"):
            self._interval_colors(layer, fields)
            imgui.end_menu()

    def _interval_colors(self, layer, fields):
        mapping = layer.owner.interval_colors
        groups = layer.track.groups
        options = [(None, "Category" if groups else "Default")]
        field = mapping.categories.field if mapping.categories else None
        if field is not None and field not in fields:
            fields = [*fields, field]
        for key in fields:
            if groups and key == groups.field:
                continue
            label = f"{key} (field)" if key in (options[0][1], "Duration") else key
            options.append((key, label))
        options.append((DURATION, "Duration"))
        if mapping.limits is not None:
            field = DURATION
        selected = self._combo("Field", options, field)
        duration = selected is DURATION
        maps = [(p, p) for p in theme.UNIFORM] if duration else CATEGORY_MAPS
        palette = mapping.palette
        if duration != (field is DURATION):
            palette = layer.owner._palettes.get(selected, "viridis" if duration else "Set2")
        if groups or selected is not None:
            palette = self._combo("Colormap", maps, palette, swatches=True)
        if selected != field or palette != mapping.palette:
            layer.owner._palettes[field] = mapping.palette
            self.viewer.color_intervals(
                layer.name, None if duration else selected, duration=duration, palette=palette
            )
        if duration:
            lo, hi = layer.owner.interval_colors.limits
            imgui.text_disabled(f"{lo:.2f} – {hi:.2f} s")

    def _interval_filter(self, layer, groups):
        imgui.align_text_to_frame_padding()
        imgui.text_disabled("Filter across panels")
        imgui.same_line(0, 12)
        if imgui.button("Show all"):
            self.viewer.show_categories(layer.name)
            imgui.close_current_popup()
        swatches = layer.swatches if layer.owner.interval_colors.indices is None else ()
        for code in self._picker(groups.names, "categories"):
            changed, visible = imgui.checkbox(
                widget_label(groups.names[code], "category", code), bool(groups.shown[code])
            )
            if changed:
                self.viewer._set_category_visible(groups, code, visible)
            if swatches:
                pos = imgui.get_item_rect_max()
                imgui.get_window_draw_list().add_circle_filled(
                    (pos.x + 9, pos.y - 11), 4, u32(swatches[code % len(swatches)])
                )
                imgui.same_line()
                imgui.dummy((12, 0))

    def _layer_color(self, panel, layer):
        flags = imgui.ColorEditFlags_

        def swatch(label, color):
            return imgui.color_button(
                label,
                imgui.color_convert_u32_to_float4(u32(color)),
                flags.no_tooltip | flags.no_drag_drop,
                (18, 18),
            )

        if swatch("##ink", layer.color):
            imgui.open_popup("##colors")
        imgui.set_item_tooltip("Layer color")
        # Keep the pointer off the Add layer submenu when the color popup closes.
        left, top = imgui.get_window_pos()
        if left > 160:
            imgui.set_next_window_pos((left - 4, top), imgui.Cond_.always, (1, 0))
        if imgui.begin_popup("##colors"):
            colors = self.ui.colors
            choices = (
                (colors.trace, *colors.comparisons)
                if layer.track.kind == "trace"
                else (colors.interval, *colors.bands)
            )
            for i, color in enumerate(choices):
                if i:
                    imgui.same_line()
                if swatch(str(i), color):
                    self.viewer.set_layer_color(panel.name, layer.name, color)
                    imgui.close_current_popup()
            if imgui.menu_item("Theme color", "", layer.custom_color is None)[0]:
                self.viewer.set_layer_color(panel.name, layer.name, None)
            imgui.end_popup()
