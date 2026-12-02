"""RoboProgress quick start: progress, success, object box and subtask of a robot episode.

    python docs/quick_start/quick_start.py                         # the example failed rollout
    python docs/quick_start/quick_start.py --video my.mp4 --task "open the drawer"

The model reads 8 frames evenly spaced over the episode (one forward pass, the benchmark protocol) and predicts, for
each of them, the task progress, the success probability, the manipulated object's box and the current subtask.

Writes <out>.png (the progress curve, and the 8 frames with their predicted object box and subtask) and
<out>.json (the predictions).
"""

import argparse
import json
import os

from roboprogress import RoboProgress
from roboprogress.config import BASE_MODEL_ID, DEFAULT_MODEL_ID
from roboprogress.helpers.video import read_video
from roboprogress.helpers.viz import format_predictions, save_episode_figure

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLE_VIDEO = os.path.join(HERE, "assets", "put_cube_in_spot_failure.mp4")
EXAMPLE_TASK = "put the cube in the green square spot"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=EXAMPLE_VIDEO)
    ap.add_argument("--task", default=EXAMPLE_TASK)
    ap.add_argument("--model", default=DEFAULT_MODEL_ID)
    ap.add_argument("--base_model", default=BASE_MODEL_ID, help="processor source (hub id or folder)")
    ap.add_argument("--out", default="roboprogress_quick_start")
    return ap.parse_args()


def main():
    args = parse_args()
    model = RoboProgress.from_pretrained(args.model, device="cuda", base_model_id=args.base_model)
    frames, fps = read_video(args.video)
    pred = model.predict(args.task, frames)  # 8 frames in -> one prediction per frame

    print(f"Task: {args.task}  ({len(frames)} frames, {fps:.0f} fps)")
    print(format_predictions(pred, fps))
    save_episode_figure(args.out + ".png", args.task, frames, pred, fps)
    with open(args.out + ".json", "w") as f:
        json.dump({"task": args.task, "fps": fps, **pred.to_dict()}, f)
    print("wrote", args.out + ".png", "and", args.out + ".json")


if __name__ == "__main__":
    main()
