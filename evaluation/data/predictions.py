"""Prediction records: what run_eval.py saves per trajectory (predictions + the targets they are scored against), and
reading them back."""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from roboprogress import RoboProgressOutput
from roboprogress.config import NUM_FRAMES
from roboprogress.data.processing import pad_frames, sample_frame_indices

META_COLUMNS = ("id", "task", "outcome", "source_dataset", "num_frames", "subset", "progress")


def targets(row: dict, indices: list[int]) -> tuple[list[float], bool]:
    """Target progress at the used frames (padding repeats the last one): the GT curve when the trajectory has one,
    else elapsed time t / (T - 1)."""
    curve = row.get("progress")
    if curve is not None:
        values = [float(np.float32(curve[i])) for i in indices]
        has_curve = True
    else:
        values = [i / max(row["num_frames"] - 1, 1) for i in indices]
        has_curve = False
    return pad_frames(values, NUM_FRAMES), has_curve


def prediction_record(row: dict, out: RoboProgressOutput) -> dict:
    """What run_eval.py saves per trajectory: its metadata, the predictions and the targets they are scored against."""
    indices = sample_frame_indices(row["num_frames"])
    target, has_curve = targets(row, indices)
    return {
        "id": row["id"], "task": row["task"], "outcome": row["outcome"],
        "source_dataset": row["source_dataset"], "subset": row.get("subset"),
        "progress": out.progress.tolist(), "success": out.success.tolist(),
        "subtask": out.subtask, "object_box": out.object_box.round(4).tolist(),
        "frame_indices": out.frame_indices, "num_used": len(indices),
        "target": target, "has_curve": has_curve,
    }


def saved_ids(path: str) -> set[str]:
    """Ids of the trajectories already in a predictions file."""
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return {json.loads(line)["id"] for line in f}


def read_predictions(out_dir: str, name: str) -> list[dict]:
    """Every saved prediction record of a benchmark (all shards)."""
    records = []
    for path in sorted(glob.glob(os.path.join(out_dir, name, "predictions_*.jsonl"))):
        with open(path) as f:
            records += [json.loads(line) for line in f]
    return records
