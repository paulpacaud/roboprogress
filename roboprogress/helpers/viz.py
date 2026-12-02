"""Figure of one episode's predictions (needs matplotlib: pip install "roboprogress[demo]").

Left, a square plot of the predicted progress over time, with the spans where it goes down in red; right, the frames
the model read, each with its predicted object box and subtask.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from roboprogress.model import RoboProgressOutput

FRAME_COLUMNS = 4  # the frames are drawn in rows of FRAME_COLUMNS, right of the plot
FRAME_WIDTH = 2.6  # inches
TITLE_HEIGHT = 0.45  # inches above each frame row
PROGRESS_COLOR = "#1f6feb"
DROP_COLOR = "#ff8182"
BOX_COLOR = "#ffcc00"
DPI = 120


def drop_spans(progress: Sequence[float]) -> list[tuple[int, int]]:
    """(first, last) index pairs of the maximal runs where progress decreases."""
    spans, start = [], None
    for k in range(len(progress) - 1):
        if progress[k + 1] < progress[k]:
            start = k if start is None else start
        elif start is not None:
            spans.append((start, k))
            start = None
    if start is not None:
        spans.append((start, len(progress) - 1))
    return spans


def format_predictions(pred: RoboProgressOutput, fps: float) -> str:
    """One line per frame read: time, progress, success probability, subtask and object box."""
    lines = ["  time  progress  success  subtask      object box (x1, y1, x2, y2)"]
    for i, p, s, sub, box in zip(pred.frame_indices, pred.progress, pred.success, pred.subtask, pred.object_box):
        lines.append(f"{i / fps:5.1f}s  {p:8.2f}  {s:7.2f}  {sub:11s}  {' '.join(f'{v:.2f}' for v in box)}")
    return "\n".join(lines)


def plot_progress(ax, times: Sequence[float], progress: Sequence[float], task: str) -> None:
    """Square progress-over-time plot, decreasing spans in red."""
    for n, (a, b) in enumerate(drop_spans(progress)):
        ax.axvspan(times[a], times[b], color=DROP_COLOR, alpha=0.25, lw=0, label="progress drop" if n == 0 else None)
    ax.plot(times, progress, "o-", color=PROGRESS_COLOR, lw=2.5, ms=6, label="progress")
    ax.set_box_aspect(1)
    ax.set_xlim(times[0], times[-1])
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("predicted progress")
    ax.set_title(f"Task: {task}", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)


def plot_frame(ax, frame: np.ndarray, box: Sequence[float], title: str) -> None:
    """A frame with its normalised xyxy object box."""
    from matplotlib.patches import Rectangle

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = box
    ax.imshow(frame)
    ax.add_patch(Rectangle((x1 * w, y1 * h), (x2 - x1) * w, (y2 - y1) * h, fill=False, color=BOX_COLOR, lw=2))
    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save_episode_figure(path: str, task: str, frames: Sequence[np.ndarray], pred: RoboProgressOutput,
                        fps: float) -> None:
    """The progress plot and the frames read, saved to `path`."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times = [i / fps for i in pred.frame_indices]
    h, w = frames[0].shape[:2]
    rows = -(-len(pred.frame_indices) // FRAME_COLUMNS)
    block_h = rows * (FRAME_WIDTH * h / w + TITLE_HEIGHT)
    fig = plt.figure(figsize=(block_h + 0.9 + FRAME_COLUMNS * FRAME_WIDTH, block_h))
    grid = fig.add_gridspec(rows, 1 + FRAME_COLUMNS, width_ratios=[block_h + 0.6] + [FRAME_WIDTH] * FRAME_COLUMNS,
                            wspace=0.05, hspace=0.25)
    plot_progress(fig.add_subplot(grid[:, 0]), times, pred.progress, task)
    for k, i in enumerate(pred.frame_indices):
        plot_frame(fig.add_subplot(grid[k // FRAME_COLUMNS, 1 + k % FRAME_COLUMNS]), frames[i], pred.object_box[k],
                   f"{times[k]:.1f}s  {pred.subtask[k]}")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
