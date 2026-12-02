"""Checkpoint loading: where the weights are, which attention kernel to use, and the head weights."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

BACKBONE_PREFIX = "model."  # checkpoint keys of the Qwen3-VL backbone; every other key is a head


def resolve_checkpoint(model_id: str) -> str:
    """A local checkpoint folder as is, else the hub repo downloaded (config and safetensors only)."""
    if os.path.isdir(model_id):
        return model_id
    return snapshot_download(model_id, allow_patterns=["*.json", "*.safetensors"])


def default_attn_implementation() -> str:
    """FlashAttention 2 when installed, else PyTorch SDPA."""
    try:
        import flash_attn  # noqa: F401

        return "flash_attention_2"
    except ImportError:
        return "sdpa"


def head_weights(path: str) -> dict[str, torch.Tensor]:
    """The non-backbone tensors (heads, region tokens) of the checkpoint folder."""
    index = json.loads(Path(path, "model.safetensors.index.json").read_text())["weight_map"]
    weights = {}
    for shard in sorted({f for k, f in index.items() if not k.startswith(BACKBONE_PREFIX)}):
        with safe_open(os.path.join(path, shard), framework="pt") as f:
            weights.update({k: f.get_tensor(k) for k in f.keys() if not k.startswith(BACKBONE_PREFIX)})
    return weights
