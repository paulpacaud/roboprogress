"""The per-frame heads read at the special tokens, and the progress decoding."""

from __future__ import annotations

import torch
import torch.nn as nn

from roboprogress.model.region import sort_corners

HEAD_DROPOUT = 0.1


def mlp_head(hidden: int, out: int, sigmoid: bool = False) -> nn.Sequential:
    """hidden -> hidden / 2 (LayerNorm, GELU) -> out, optionally followed by a sigmoid."""
    layers = [nn.Linear(hidden, hidden // 2), nn.LayerNorm(hidden // 2), nn.GELU(), nn.Dropout(HEAD_DROPOUT),
              nn.Linear(hidden // 2, out)]
    return nn.Sequential(*layers, *([nn.Sigmoid()] if sigmoid else []))


class SortCorners(nn.Module):
    """xyxy boxes with x1 <= x2 and y1 <= y2."""

    def forward(self, boxes: torch.Tensor) -> torch.Tensor:
        return sort_corners(boxes)


def progress_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """[..., PROGRESS_BINS] logits -> expected progress in [0, 1] (bins at linspace(0, 1, PROGRESS_BINS))."""
    centers = torch.linspace(0.0, 1.0, logits.shape[-1], device=logits.device)
    return (torch.softmax(logits.float(), dim=-1) * centers).sum(dim=-1).clamp(0.0, 1.0)
