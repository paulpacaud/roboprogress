"""Region tokens: the predicted object box is used to zoom into each frame.

Per frame, the object box and a wider context box around it are cropped from the frame's pixels, re-encoded by the
vision tower at REGION_ZOOM_TOKENS x REGION_ZOOM_TOKENS image tokens, average-pooled to REGION_GRID x REGION_GRID and
written into the frame's <|region|> tokens (plus a region-type embedding and a projection of the box coordinates).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from roboprogress.config import COORD_MLP_DIM, NUM_REGIONS, REGION_CONTEXT_SCALE, REGION_GRID, REGION_ZOOM_TOKENS

IMAGE_CHANNELS = 3


class RegionTokens(nn.Module):
    """Region-type embedding + projection of the region's normalised xyxy box, added to the zoomed features."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.type_embed = nn.Embedding(NUM_REGIONS, hidden_dim)
        self.coord_proj = nn.Sequential(nn.Linear(4, COORD_MLP_DIM), nn.GELU(), nn.Linear(COORD_MLP_DIM, hidden_dim))

    def extras(self, boxes: torch.Tensor) -> torch.Tensor:
        """[M, NUM_REGIONS, 4] -> [M, NUM_REGIONS, hidden]."""
        return self.type_embed.weight.unsqueeze(0) + self.coord_proj(boxes.to(self.type_embed.weight.dtype))


def sort_corners(boxes: torch.Tensor) -> torch.Tensor:
    """[..., 4] xyxy boxes with x1 <= x2 and y1 <= y2."""
    x1, x2 = torch.minimum(boxes[..., 0], boxes[..., 2]), torch.maximum(boxes[..., 0], boxes[..., 2])
    y1, y2 = torch.minimum(boxes[..., 1], boxes[..., 3]), torch.maximum(boxes[..., 1], boxes[..., 3])
    return torch.stack([x1, y1, x2, y2], dim=-1)


def region_boxes(boxes: torch.Tensor, min_w: torch.Tensor, min_h: torch.Tensor) -> torch.Tensor:
    """[M, 4] object boxes -> [M, NUM_REGIONS, 4]: the object box enlarged to at least one token cell (min_w, min_h)
    and kept inside the image, then the context box (object box scaled by REGION_CONTEXT_SCALE, clipped)."""
    x1, y1, x2, y2 = sort_corners(torch.nan_to_num(boxes.float(), nan=0.5).clamp(0.0, 1.0)).unbind(-1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w = torch.maximum(x2 - x1, min_w.float().clamp(max=1.0))
    h = torch.maximum(y2 - y1, min_h.float().clamp(max=1.0))
    cx = torch.minimum(torch.maximum(cx, w / 2), 1.0 - w / 2)
    cy = torch.minimum(torch.maximum(cy, h / 2), 1.0 - h / 2)
    obj = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], dim=-1)
    cw, ch = w * REGION_CONTEXT_SCALE, h * REGION_CONTEXT_SCALE
    ctx = torch.stack([cx - cw / 2, cy - ch / 2, cx + cw / 2, cy + ch / 2], dim=-1).clamp(0.0, 1.0)
    return torch.stack([obj, ctx], dim=-2)


def _patches_to_grid(x: torch.Tensor, h: int, w: int, merge: int) -> torch.Tensor:
    """[h * w, D] patches in Qwen-VL order (row-major over merge windows, row-major inside) -> [h, w, D]."""
    x = x.reshape(h // merge, w // merge, merge, merge, -1).permute(0, 2, 1, 3, 4)
    return x.reshape(h, w, -1)


def unpatchify_image(rows: torch.Tensor, h: int, w: int, merge: int, patch: int, temporal: int) -> torch.Tensor:
    """One image's processor rows [h * w, C * temporal * patch * patch] -> the normalised image [C, h * patch,
    w * patch]."""
    x = rows.reshape(h * w, IMAGE_CHANNELS, temporal, patch, patch)[:, :, 0]
    grid = _patches_to_grid(x.reshape(h * w, -1), h, w, merge)
    grid = grid.reshape(h, w, IMAGE_CHANNELS, patch, patch).permute(2, 0, 3, 1, 4)
    return grid.reshape(IMAGE_CHANNELS, h * patch, w * patch)


def crop_regions(image: torch.Tensor, boxes: torch.Tensor, size: int) -> torch.Tensor:
    """Bilinear crops of image [C, H, W] inside boxes [R, 4] (normalised xyxy), resized to size x size: [R, C, size,
    size]."""
    R = boxes.shape[0]
    boxes = boxes.float()
    steps = (torch.arange(size, device=boxes.device, dtype=torch.float32) + 0.5) / size
    xs = boxes[:, 0:1] + steps[None, :] * (boxes[:, 2:3] - boxes[:, 0:1])
    ys = boxes[:, 1:2] + steps[None, :] * (boxes[:, 3:4] - boxes[:, 1:2])
    grid = torch.stack(
        [(xs * 2 - 1)[:, None, :].expand(R, size, size), (ys * 2 - 1)[:, :, None].expand(R, size, size)], dim=-1
    )
    img = image.float().unsqueeze(0).expand(R, -1, -1, -1)
    return F.grid_sample(img, grid, mode="bilinear", padding_mode="border", align_corners=False)


def patchify_crops(crops: torch.Tensor, merge: int, patch: int, temporal: int) -> torch.Tensor:
    """[R, C, H, W] images -> processor rows [R * (H / patch) * (W / patch), C * temporal * patch * patch]."""
    R, C, H, W = crops.shape
    gh, gw = H // patch, W // patch
    x = crops.reshape(R, C, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.permute(0, 2, 5, 3, 6, 1, 4, 7)
    x = x.unsqueeze(6).expand(-1, -1, -1, -1, -1, -1, temporal, -1, -1)
    return x.reshape(R * gh * gw, C * temporal * patch * patch)


def encode_zoom_regions(
    visual: nn.Module, pixel_values: torch.Tensor, image_grid_thw: torch.Tensor, regions: torch.Tensor, merge: int,
    patch: int, temporal: int,
) -> torch.Tensor:
    """Zoomed features of every image of the batch: regions [M, NUM_REGIONS, 4] (M = number of images, sequence
    order) -> [M, NUM_REGIONS, REGION_GRID ** 2, D]."""
    size = REGION_ZOOM_TOKENS * merge * patch
    crops, offset = [], 0
    for m, (t, h, w) in enumerate(image_grid_thw.tolist()):
        image = unpatchify_image(pixel_values[offset : offset + h * w], h, w, merge, patch, temporal)
        crops.append(crop_regions(image, regions[m], size))
        offset += t * h * w
    dtype = next(visual.parameters()).dtype
    rows = patchify_crops(torch.cat(crops, dim=0), merge, patch, temporal).to(dtype)
    n_crops = rows.shape[0] // (REGION_ZOOM_TOKENS * merge) ** 2
    grid_thw = torch.tensor([[1, REGION_ZOOM_TOKENS * merge, REGION_ZOOM_TOKENS * merge]] * n_crops,
                            dtype=torch.long, device=pixel_values.device)
    out = visual(rows, grid_thw=grid_thw)
    embeds = out[0] if isinstance(out, (tuple, list)) else getattr(out, "pooler_output", out)
    embeds = embeds.reshape(n_crops, REGION_ZOOM_TOKENS, REGION_ZOOM_TOKENS, -1).permute(0, 3, 1, 2).float()
    pooled = F.adaptive_avg_pool2d(embeds, REGION_GRID)
    return pooled.permute(0, 2, 3, 1).reshape(len(regions), NUM_REGIONS, REGION_GRID**2, -1)
