# Video and pose

A movie is a view like the others. It shows the frame at the cursor, with the tracked body parts on it.

![A movie of a blob with a line from nose to tail that plays beside its coordinates](images/video.webp)

```python
camera = viz.Video(
    "mouse.mp4",
    t=frame_times,  # one time in seconds for each frame
    pose=pose,      # columns nose_x, nose_y, tail_x, tail_y
    connections=[("nose", "tail")],
)
viewer = viz.show({"camera": camera, "pose": pose})
viewer.set_color("camera", {"nose": "deepskyblue"})
viewer.set_marks("camera", brightness=1.4)
```

Click the video, then press **←** and **→** to step through its frames. [video.py](basics.md#video-and-pose) makes a movie of its own, and the [tracked mouse](use-cases.md#a-tracked-mouse) is a recording.

## Frame times

Pair each local movie with one finite timestamp per frame, sorted in presentation order. An array works, and so does a `Ts` or `Tsd` with these timestamps. Keep the original recording clock for both video and Pynapple data.

The video shows the last frame at or before the cursor. Before its first and after its last timestamp it says **Outside recording**. Playback skips frames that take too long to decode. While you drag, the previous frame stays until the next one is ready.

## Body parts

![A DLC video with four points on the mouse and lines connecting the snout, ears and tail base. The inspector lists each point with its position.](images/gallery-dlc-pose.png)

- **The frame.** Pass a `TsdFrame` as `pose` with one row per video frame and matching timestamps in seconds. Name each pair `<part>_x` and `<part>_y`, in any column order. The viewer ignores extra columns such as likelihoods.
- **Coordinates** are image pixels with the origin at the top left and y increasing downwards.
- **Missing points.** Keep a row for every frame and use `NaN` for missing coordinates. A missing or out-of-image point hides just that point and its attached lines.
- **Lines.** `connections` are the pairs of parts to link. Omit them for points alone.
- **While seeking** the overlay follows the displayed frame, even when decoding trails the cursor.
- **Show and color.** Open the inspector of the video to switch **Points** and **Links** independently, as `viewer.show_pose` does, or to color a body part.
