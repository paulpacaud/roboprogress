# Quick start

```bash
python docs/quick_start/quick_start.py
```

This runs RoboProgress on `assets/put_cube_in_spot_failure.mp4`, a failed SO-100 rollout of *"put the cube in the
green square spot"*: the first grasp loses the cube, and the second attempt drops it outside the spot. The frames are
resized to 240 px high, the resolution of the training videos. The model reads 8 frames evenly spaced over the episode
in one forward pass (the benchmark protocol). The script prints the predictions and writes
`roboprogress_quick_start.png` (and the predictions as `.json`):

- left: predicted progress over the episode; red spans mark where progress goes down, at both
  setbacks;
- right: the 8 frames the model reads, each with its predicted object box and subtask.

![quick start output](assets/example_output.png)

Use your own video with `--video my_episode.mp4 --task "your instruction"`.

From Python:

```python
from roboprogress import RoboProgress
from roboprogress.helpers.video import read_video
from roboprogress.helpers.viz import save_episode_figure

model = RoboProgress.from_pretrained("paulpacaud/RoboProgress-Qwen3VL-4B")
frames, fps = read_video("my_episode.mp4")   # RGB frames resized to 240 px high
pred = model.predict(task, frames)           # 8 predictions, one per frame read
save_episode_figure("my_episode.png", task, frames, pred, fps)
```

`frames` are the episode's RGB frames in time order (H x W x 3 uint8 arrays or PIL images), used at their own
resolution: resize them to about 240 px high, like the training data (`read_video` does it). `pred.frame_indices`
gives the frame of each prediction. The boxes are normalized `(x1, y1, x2, y2)` coordinates in [0, 1].
`pred.to_dict()` gives the predictions as JSON-serialisable lists.
