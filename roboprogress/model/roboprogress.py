"""RoboProgress: Qwen3-VL backbone + per-frame progress, success, subtask and object-box heads."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from roboprogress.config import (
    BASE_MODEL_ID,
    DEFAULT_MODEL_ID,
    OBJ_TOKEN,
    PROG_TOKEN,
    PROGRESS_BINS,
    REGION_TOKEN,
    SUBTASK_DIM,
    SUBTASK_TOKEN,
)
from roboprogress.data.processing import (
    add_special_tokens,
    build_inputs,
    pad_frames,
    sample_frame_indices,
    to_pil,
)
from roboprogress.model.heads import SortCorners, mlp_head, progress_from_logits
from roboprogress.model.loading import default_attn_implementation, head_weights, resolve_checkpoint
from roboprogress.model.region import RegionTokens, encode_zoom_regions, region_boxes

ASSETS = Path(__file__).parent.parent / "assets"


@dataclass
class RoboProgressOutput:
    """Per-frame predictions of one episode: one per frame read, NUM_FRAMES of them (padding frames included)."""

    progress: np.ndarray  # [T] task progress in [0, 1]
    success: np.ndarray  # [T] probability that the task is completed at that frame
    object_box: np.ndarray  # [T, 4] normalised xyxy box of the manipulated object
    subtask: list[str]  # [T] current manipulation primitive
    subtask_scores: np.ndarray  # [T, num_primitives] cosine similarity to each primitive
    progress_logits: np.ndarray  # [T, PROGRESS_BINS]
    frame_indices: list[int]  # episode frame of each prediction (repeated for padding frames)

    def to_dict(self) -> dict:
        """The per-frame predictions as JSON-serialisable lists (logits and subtask scores left out)."""
        return {"frame_indices": list(self.frame_indices), "progress": self.progress.tolist(),
                "success": self.success.tolist(), "object_box": self.object_box.tolist(), "subtask": list(self.subtask)}


class RoboProgress(nn.Module):
    def __init__(self, backbone: nn.Module, processor, hidden: int):
        super().__init__()
        self.model = backbone  # Qwen3VLModel (visual + language_model)
        self.processor = processor
        self.progress_head = mlp_head(hidden, PROGRESS_BINS)
        self.success_head = mlp_head(hidden, 1)
        self.object_box_head = nn.Sequential(*mlp_head(hidden, 4, sigmoid=True), SortCorners())
        self.subtask_head = mlp_head(hidden, SUBTASK_DIM)
        self.region_tokens = RegionTokens(hidden)
        vocab = json.loads((ASSETS / "subtask_vocab.json").read_text())
        self.primitives = [name for name, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        # float32 on purpose (not a buffer: model.to(bfloat16) would round it)
        self.primitive_embeddings = torch.from_numpy(np.load(ASSETS / "subtask_embeddings.npy")).float()
        tok = processor.tokenizer
        self.token_ids = {name: tok.convert_tokens_to_ids(name) for name in (PROG_TOKEN, OBJ_TOKEN, SUBTASK_TOKEN,
                                                                               REGION_TOKEN)}

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_MODEL_ID,
        device: str | torch.device = "cuda",
        base_model_id: str = BASE_MODEL_ID,
        attn_implementation: Optional[str] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> "RoboProgress":
        """Load from a HuggingFace repo id or a local folder. `base_model_id` (repo id or local copy of
        Qwen3-VL-4B-Instruct) only provides the processor; every weight comes from `model_id`."""
        path = resolve_checkpoint(model_id)
        processor = AutoProcessor.from_pretrained(base_model_id, do_sample_frames=False, padding_side="right")
        add_special_tokens(processor.tokenizer)
        full = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=dtype, attn_implementation=attn_implementation or default_attn_implementation())
        backbone = full.model
        vocab = backbone.get_input_embeddings().weight.shape[0]
        if vocab != len(processor.tokenizer):
            raise ValueError(f"tokenizer has {len(processor.tokenizer)} tokens, checkpoint embeddings {vocab}")
        model = cls(backbone, processor, backbone.config.text_config.hidden_size)
        model._load_heads(head_weights(path))
        # Heads in `dtype`; the backbone stays as loaded (its rotary inv_freq buffers keep float32: casting the whole
        # model to bfloat16 would round them and shift every prediction, as in the original evaluation code).
        for name, module in model.named_children():
            if name != "model":
                module.to(dtype=dtype)
        return model.to(device=device).eval()

    def _load_heads(self, weights: dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(weights, strict=False)
        missing = [k for k in missing if not k.startswith("model.")]
        if missing or unexpected:
            raise RuntimeError(f"head weights: missing {missing}, unexpected {unexpected}")

    @property
    def device(self) -> torch.device:
        return self.progress_head[0].weight.device

    # ------------------------------------------------------------------ forward
    def _token_states(self, hidden: torch.Tensor, input_ids: torch.Tensor, token: str) -> torch.Tensor:
        """[B, T, H] hidden states at the T occurrences of `token` in each sequence."""
        mask = input_ids == self.token_ids[token]
        return hidden[mask].reshape(input_ids.shape[0], -1, hidden.shape[-1])

    def _backbone(self, inputs: dict, region_values: Optional[torch.Tensor] = None) -> torch.Tensor:
        hook = None
        if region_values is not None:
            positions = inputs["input_ids"] == self.token_ids[REGION_TOKEN]

            def fill(module, args, output):
                output = output.clone()
                output[positions] = region_values.to(output.dtype)
                return output

            hook = self.model.get_input_embeddings().register_forward_hook(fill)
        try:
            out = self.model(**inputs, output_hidden_states=True, return_dict=True)
        finally:
            if hook is not None:
                hook.remove()
        return out.hidden_states[-1]

    def _region_values(self, inputs: dict, boxes: torch.Tensor) -> torch.Tensor:
        """<|region|> input embeddings [n_region_tokens, H] (sequence order) from the first-pass boxes [B, T, 4]."""
        image_processor = self.processor.image_processor
        merge, patch = image_processor.merge_size, image_processor.patch_size
        grid = inputs["image_grid_thw"]
        boxes = boxes.reshape(-1, 4).float()  # one box per image, sequence order
        min_w = 1.0 / (grid[:, 2] // merge).float()
        min_h = 1.0 / (grid[:, 1] // merge).float()
        regions = region_boxes(boxes, min_w.to(boxes.device), min_h.to(boxes.device))  # [M, 2, 4]
        feats = encode_zoom_regions(self.model.visual, inputs["pixel_values"], grid, regions, merge, patch,
                                    image_processor.temporal_patch_size)  # [M, 2, 9, D]
        dtype = self.model.get_input_embeddings().weight.dtype
        values = feats.to(dtype) + self.region_tokens.extras(regions).unsqueeze(2)
        return values.reshape(-1, values.shape[-1])  # [M * REGION_TOKENS_PER_FRAME, H]

    @torch.no_grad()
    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw) -> dict[str, torch.Tensor]:
        """Two backbone passes: the first gives the object boxes (region tokens on their own embedding), the second
        reads every head with the region tokens filled with the zoomed features. Returns [B, T, ...] tensors."""
        inputs = dict(input_ids=input_ids, attention_mask=attention_mask, pixel_values=pixel_values,
                      image_grid_thw=image_grid_thw)
        hidden = self._backbone(inputs)
        boxes = self._per_sample(self.object_box_head, self._token_states(hidden, input_ids, OBJ_TOKEN))
        hidden = self._backbone(inputs, region_values=self._region_values(inputs, boxes))
        prog = self._token_states(hidden, input_ids, PROG_TOKEN)
        subtask = self._per_sample(lambda h: F.normalize(self.subtask_head(h), dim=-1),
                                   self._token_states(hidden, input_ids, SUBTASK_TOKEN))
        return {
            "progress_logits": self._per_sample(self.progress_head, prog).float(),
            "success_logits": self._per_sample(self.success_head, prog).float().squeeze(-1),
            "object_box": self._per_sample(self.object_box_head,
                                           self._token_states(hidden, input_ids, OBJ_TOKEN)).float(),
            "subtask_embedding": subtask.float(),
        }

    @staticmethod
    def _per_sample(head, states: torch.Tensor) -> torch.Tensor:
        """`head` on each sample's [T, H] states, stacked: a bf16 matmul over [B, T, H] can pick another kernel and
        round differently, so the heads run per sample as in the training / evaluation code."""
        return torch.stack([head(s) for s in states])

    # ------------------------------------------------------------------ high-level API
    def _run(self, tasks: Sequence[str], clips: Sequence[Sequence[Image.Image]],
             frame_indices: Sequence[list[int]]) -> list[RoboProgressOutput]:
        """One forward on clips of the same length (PIL frames): per clip, the outputs of each of its frames, read from
        the episode frames `frame_indices`."""
        batch = build_inputs(self.processor, tasks, clips).to(self.device)
        out = self(batch["input_ids"], batch["attention_mask"], batch["pixel_values"], batch["image_grid_thw"])
        progress = progress_from_logits(out["progress_logits"]).cpu().numpy()
        # sigmoid in the heads' dtype (bf16), as in the evaluation code; the float32 logits hold the bf16 values exactly
        success = torch.sigmoid(out["success_logits"].to(self.success_head[0].weight.dtype)).float().cpu().numpy()
        scores = (out["subtask_embedding"].cpu() @ self.primitive_embeddings.T).numpy()
        return [RoboProgressOutput(
            progress=progress[b], success=success[b], object_box=out["object_box"][b].cpu().numpy(),
            subtask=[self.primitives[i] for i in scores[b].argmax(-1)], subtask_scores=scores[b],
            progress_logits=out["progress_logits"][b].cpu().numpy(), frame_indices=list(frame_indices[b]),
        ) for b in range(len(clips))]

    def predict_batch(self, tasks: Sequence[str], episodes: Sequence[Sequence]) -> list[RoboProgressOutput]:
        """Predictions for a batch of (instruction, episode) pairs. Each episode (its RGB frames in time order, uint8
        HxWx3 arrays or PIL images) is read as NUM_FRAMES frames evenly spaced over it, first and last included, and
        gets one prediction per frame read. This is the benchmark protocol."""
        clips, used = [], []
        for frames in episodes:
            indices = sample_frame_indices(len(frames))
            used.append(pad_frames(indices))
            clips.append(pad_frames([to_pil(frames[i]) for i in indices]))
        return self._run(tasks, clips, used)

    def predict(self, task: str, frames: Sequence) -> RoboProgressOutput:
        """Predictions for one episode (`frames`: its RGB frames in time order), see predict_batch."""
        return self.predict_batch([task], [frames])[0]
