# Intervals

An `IntervalSet` is a row of bands. Its metadata can label, color and filter them, such as trials by choice and outcome.

![Trials that get labels, a row for each choice, colors for the outcome, and filters](images/intervals.webp)

```python
bouts = nap.IntervalSet(
    start=[0, 4, 8], end=[3, 7, 10],
    metadata={"action": ["Rest", "Explore", "Rest"], "place": ["Nest", "Arena", "Arena"]},
)
viewer = viz.show({"bouts": bouts})
viewer.group_intervals("bouts", "action", separate=True)  # a row for each action
viewer.set_color("bouts", by="place")
```

With the mouse, click the name **bouts** and use the arrow in the head of a column. [intervals.py](basics.md#intervals) takes these steps.

## Labels

An interval set opens with the labels of its `label` or `category` [metadata](https://pynapple.org/generated/pynapple.IntervalSet.set_info.html), or else of its first text field with 2 to 12 different values. They name and color the bands.

- **Label by it** writes the values on the intervals and lists them in the inspector. A few directions, such as the orientation of each trial, can be labels too. Turn it off for none.
- **A row for each** gives each visible label its own row.
- **Color** can follow another field than the labels, such as the place of each action, or the length of the intervals.
- **Names** under **Style** writes the label where the full text fits, or the number of an interval without one.
- Point at a label and its intervals stand out in every plot, while the others step back.

## Filters

- A list of the labels or a histogram of the numbers filters the intervals. In the column **length** drag the handles to leave out shorter or longer ones.
- The eye beside a label hides its intervals. A filter counts for every view, the arrows and loops, also when other labels take over. The original interval IDs stay. **Missing (null)** distinguishes missing values from the text `Missing` when both occur.

| Call | Effect |
|---|---|
| `viewer.group_intervals("bouts", "action")` | Label the bouts in one row. Pass `separate=True` for one row per action, `named=False` for no text on the intervals, `labels=[...]` for [all that can occur](editing.md#choose-the-labels) in their order or `None` as the field for no labels. |
| `viewer.set_category_visible("bouts", "Rest", False)` | Hide resting bouts. `None` stands for those without a label. Call `viewer.show_categories("bouts")` to restore all actions. |
| `viewer.filter_rows("bouts", "place", labels=["Arena"])` | Show only bouts in the arena, whatever labels them. |
| `viewer.show_lengths("bouts", shortest=0.5, longest=10)` | Show only bouts of 0.5 to 10 s. Leave out a bound to have none. |
| `viewer.replace("bouts", found)` | Show another `IntervalSet` under this name, such as what a detector finds with a new [threshold](traces.md#thresholds). Time, layout, labels, colors and filters stay. It has to lie within the session. |

To put intervals over another plot, see [layers](layout.md#layers).
