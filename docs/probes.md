# Shared probes

Use one `viz.Probe` for all views on the same physical probe. Give each recorded contact an ID, a position in µm and the ID of its shank. Each row of `xy_um` is an (x, y) pair. Higher y appears toward the top. Omit `shank_ids` for a single shank. If some shanks have no contacts, pass the IDs of all of them in their order, such as `shanks=range(4)`, to see those as well.

```python
probe = viz.Probe("Probe A", contact_ids=ids, positions=xy_um, shank_ids=shanks)
lfp.set_info(contact_id=contacts_in_lfp_column_order)
units.set_info(peak_contact=contacts_in_unit_index_order)
viewer = viz.show(
    {"LFP": lfp, "units": units},
    probes={"LFP": probe, "units": probe}, units={"LFP": "µV"},
)
viewer.set_color("LFP", by="shank")
viewer.set_color("units", by="shank")
```

| Input | How rows match contacts |
|---|---|
| `TsdFrame` | Give each original column a distinct `contact_id`. Without this field the original column labels must be contact IDs. A subset or a reordered frame works. |
| `TsGroup` | Give each unit a `peak_contact`. Multiple units may share a contact. Alternatively supply `x_um`, `y_um` and, for multiple shanks, `shank`. The nearest contact on that shank wins, breaking ties in probe order. |

Use unique integer or string contact IDs across the whole probe. Match the ID types exactly. Supplied shanks must agree with the contacts. Both views get the fields **shank**, **x_um** and **y_um** for sorting and coloring, and **shank** has the same colors in all of them.

![A probe with four shanks beside the LFP traces and the raster, each shank in its own shade of blue. The contact of the selected unit is white.](images/linked-probe.png)

Each probe is a view with the name you gave it, so `hide`, `show`, `maximize`, `inspect` and layouts take that name. It must differ from the names of the inputs. In the [four-shank example](https://github.com/8Nero/viz/blob/main/examples/basics/linked_probe.py), 384 channels are stored in shuffled order. Both views use shank colors and depth order to show the same traveling burst.

- **Drag a box** to keep its contacts in every view that follows. **Esc** cancels the box. An empty one or a double-click brings all contacts back.
- **Click the number at the tip of a shank** to keep only that shank. Shift-click adds or drops it. A second click brings all back.
- **Click a contact** to select it and its row in the other views, or the first of several units on it. Selecting a channel or a unit marks its contact in turn. Hovering highlights the contact and all of its rows without a click, and the name line tells them. The selection is dropped once its contact or row is left out.
- **The table of contacts.** Click the name of the probe for a list of all contacts with their shank, position and rows. Its heads, eyes and search work as [for channels](controls.md#the-inspector), but for every view that follows: filter **y_um** to keep a range of depths, or hide a broken contact with its eye. A box or a shank picked on the probe replaces that choice, and ends a filter that it does not fit.
- **On its side.** By itself the depth goes along the longer side of the view. Drag the name of the probe to the top or bottom edge of the window, or pass a layout such as `["Probe A", "LFP", "units"]`, and the probe lies in a [low row](images/probe-on-its-side.png) with its tips at the left. **Stand Probe A upright** and **Lay Probe A on its side** in [Find](controls.md#find), or `viewer.set_orientation("Probe A", "upright")`, keep it **upright** or **sideways** wherever it is.
- **LFP or units.** The probe shows one input at a time, with its name beside that of the probe. A bright contact has a row on show there. A faint one is left out or skipped by **Every**. A dim one has no row in this input, such as a contact without a unit. Click the name of the input to choose another, or use **Shows** in the inspector or `viewer.set_probe("Probe A", shows="units")`. Until you do, it is the first view that follows, and an image only without any other.
- **Density of units.** While the probe shows units, bars beside each shank tell how many lie at each depth. Every unit on show is one piece in its own color, so a bar also tells which labels meet there.
- **Colors.** The rows of the first probe are blue, those of the second one ochre, then teal and purple. Colored by **shank** they have shades of that color, from the first shank to the last. A contact has the color of its row in the input on show, or gray without one. Of several units the first one on show gives the color. **Color** or `viewer.set_color("Probe A", by="y_um")` follows a position instead and changes nothing else. A probe that shows no input has the colors of the depth.
- **Every … depths** in the inspector shows every nth depth row from the lowest selected row on each shank. The contacts in between turn faint as long as the probe shows a frame. The raster keeps all units in the selection. The head of the inspector tells how many contacts are kept.
- **Follow the probe.** The switch **Follows** in the inspector of a view tells whether its rows follow the probe named beside it. Turn it off to keep the current rows. Hiding a channel by hand turns it off too, while the units go on following. A [filter](controls.md#the-inspector) does not: both count together. Click the name to open the probe.
- A view without any rows left stays in place and stops its data reads. Paths keep their X and Y columns.

In Python, `viewer.select_contacts("Probe A", ids, step=4)` sets the selection and the step, and `viewer.filter_rows("Probe A", "y_um", low=200, high=400)` keeps the contacts at these depths. The probe is its name or the object. Pass `targets=["LFP"]` to leave other views unchanged. `viewer.selected_contacts(probe)` returns the kept contact IDs in probe order, before the step. `viewer.select_contacts(probe)` restores all rows and targets.

**Open Ephys and Kilosort4.** Use the geometry for the recorded stream. For example, [ProbeInterface's Open Ephys reader](https://probeinterface.readthedocs.io/en/main/neuropixels_readers.html) reads the experiment's `settings.xml`. Its [probe attributes](https://probeinterface.readthedocs.io/en/main/api.html) include `contact_ids`, `contact_positions`, `shank_ids` and `device_channel_indices`. Use the device mapping and your preprocessing column order to match the LFP. For sorted units, follow the [Kilosort channel map](https://kilosort.readthedocs.io/en/latest/export_files.html) back to the sorter input and then to contact IDs. Keep the same coordinate origin for contact and unit positions.
