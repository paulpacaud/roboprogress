"""Reading an episode video into the frames RoboProgress expects (needs opencv: pip install "roboprogress[demo]")."""

from __future__ import annotations

import numpy as np

FRAME_HEIGHT = 240  # the training videos are stored about 240 px high


def read_video(path: str, height: int = FRAME_HEIGHT) -> tuple[list[np.ndarray], float]:
    """All RGB frames of the video, resized to `height` pixels (area interpolation), and the frame rate."""
    import cv2

    cap = cv2.VideoCapture(path)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        bgr = cv2.resize(bgr, (int(round(w * height / h)), height), interpolation=cv2.INTER_AREA)
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frame decoded from {path}")
    return frames, fps
