# Shared probes

A `viz.Probe` tells where the contacts of a recording lie. The LFP and the units that share one follow the contacts you choose on it.

![A probe with four shanks whose chosen contacts decide which LFP traces and units show](images/probe.webp)

```python
probe = viz.Probe("Probe A", contact_ids=ids, positions=xy_um, shank_ids=shanks)
lfp.set_info(contact_id=contacts_in_lfp_column_order)
units.set_info(peak_contact=contacts_in_unit_index_order)
session = {
    "lfp": viz.Traces(lfp, unit="µV", probe=probe, color_by="shank"),
    "units": viz.Raster(units, probe=probe, color_by="shank"),
}
viewer = viz.show(session)
viewer.select_contacts("Probe A", step=4)  # every 4th depth
```

With the mouse, drag a box on the probe to keep its contacts, and double-click to bring all back. [probe.py](basics.md#probes) has 384 channels in shuffled order. Both of its views use shank colors and depth order to show the same traveling burst.

## Link rows to contacts

- **The probe.** Give each recorded contact an ID, a position in µm and the ID of its shank. Each row of `xy_um` is an (x, y) pair. Higher y appears toward the top. Omit `shank_ids` for a single shank. If some shanks have no contacts, pass the IDs of all of them in their order, such as `shanks=range(4)`, to see those as well.
- **IDs** are unique integers or strings across the whole probe. Match the ID types exactly. Supplied shanks must agree with the contacts.
- **Fields.** Both views get **shank**, **x_um** and **y_um** for sorting and coloring, and **shank** has the same colors in all of them.
- **Plain objects** can be linked as well, with `viz.show(..., probes={"lfp": probe, "units": probe})`.

| Input | How rows match contacts |
|---|---|
| `TsdFrame` | Give each original column a distinct `contact_id`. Without this field the original column labels must be contact IDs. A subset or a reordered frame works. |
| `TsGroup` | Give each unit a `peak_contact`. Multiple units may share a contact. Alternatively supply `x_um`, `y_um` and, for multiple shanks, `shank`. The nearest contact on that shank wins, breaking ties in probe order. |

## Choose contacts

![A probe with four shanks beside the LFP traces and the raster, each shank in its own shade of blue. The contact of the selected unit is white.](images/linked-probe.png)

- **Drag a box** to keep its contacts in every view that follows. **Esc** cancels the box. An empty one or a double-click brings all contacts back.
- **Click the number at the tip of a shank** to keep only that shank. Shift-click adds or drops it. A second click brings all back.
- **Click a contact** to select it and its row in the other views, or the first of several units on it. Selecting a channel or a unit marks its contact in turn. Hovering highlights the contact and all of its rows without a click, and the name line tells them. The selection is dropped once its contact or row is left out.
- **The table of contacts.** Click the name of the probe for a list of all contacts with their shank, position and rows. Its heads, eyes and search work as [for channels](inspector.md), but for every view that follows: filter **y_um** to keep a range of depths, or hide a broken contact with its eye. A box or a shank picked on the probe replaces that choice, and ends a filter that it does not fit.
- **Every … depths** in the inspector shows every nth depth row from the lowest selected row on each shank. The contacts in between turn faint as long as the probe shows a frame. The raster keeps all units in the selection. The head of the inspector tells how many contacts are kept.
- **Follow the probe.** The switch **Follows** in the inspector of a view tells whether its rows follow the probe named beside it. Turn it off to keep the current rows. Hiding a channel by hand turns it off too, while the units go on following. A [filter](inspector.md) does not: both count together. Click the name to open the probe.
- A view without any rows left stays in place and stops its data reads. Paths keep their X and Y columns.

```python
viewer.select_contacts("Probe A", ids[:96], step=4)       # every 4th depth of these
viewer.filter_rows("Probe A", "y_um", low=200, high=400)  # these depths
viewer.select_contacts("Probe A", ids[:96], targets=["lfp"])  # only this view
viewer.selected_contacts("Probe A")                       # the kept IDs, before the step
viewer.select_contacts("Probe A")                         # all rows and targets again
```

The probe is its name or the object. `selected_contacts` returns the IDs in probe order.

## The probe as a view

![The probe lies on its side above the LFP and the raster, with its tips at the left](images/probe-on-its-side.png)

Each probe is a view with the name you gave it, so `hide`, `show`, `maximize`, `inspect` and layouts take that name. It must differ from the names of the inputs.

- **On its side.** By itself the depth goes along the longer side of the view. Drag the name of the probe to the top or bottom edge of the window, or pass a layout such as `["Probe A", "lfp", "units"]`, and the probe lies in a low row with its tips at the left. **Stand Probe A upright** and **Lay Probe A on its side** in [Find](controls.md#find), or `viewer.set_orientation("Probe A", "upright")`, keep it **upright** or **sideways** wherever it is.
- **LFP or units.** The probe shows one input at a time, with its name beside that of the probe. A bright contact has a row on show there. A faint one is left out or skipped by **Every**. A dim one has no row in this input, such as a contact without a unit. Click the name of the input to choose another, or use **Shows** in the inspector or `viewer.set_probe("Probe A", shows="units")`. Until you do, it is the first view that follows, and an image only without any other.
- **Density of units.** While the probe shows units, bars beside each shank tell how many lie at each depth. Every unit on show is one piece in its own color, so a bar also tells which labels meet there.
- **Colors.** The rows of the first probe are blue, those of the second one ochre, then teal and purple. Colored by **shank** they have shades of that color, from the first shank to the last. A contact has the color of its row in the input on show, or gray without one. Of several units the first one on show gives the color. **Color** or `viewer.set_color("Probe A", by="y_um")` follows a position instead and changes nothing else. A probe that shows no input has the colors of the depth.

## Open Ephys and Kilosort4

Use the geometry for the recorded stream. For example, [ProbeInterface's Open Ephys reader](https://probeinterface.readthedocs.io/en/main/neuropixels_readers.html) reads the experiment's `settings.xml`. Its [probe attributes](https://probeinterface.readthedocs.io/en/main/api.html) include `contact_ids`, `contact_positions`, `shank_ids` and `device_channel_indices`. Use the device mapping and your preprocessing column order to match the LFP. For sorted units, follow the [Kilosort channel map](https://kilosort.readthedocs.io/en/latest/export_files.html) back to the sorter input and then to contact IDs. Keep the same coordinate origin for contact and unit positions.
